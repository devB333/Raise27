"""Stage 6: the frozen base model with a trained probe attached.

`ProbedModel` loads a base model and a probe checkpoint, registers a forward hook at the
probe's layer, and returns a hallucination score alongside the generated text.

The base model is not tuned for Q&A, so generation stops at the first newline or EOS and
only the answer tokens are scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from .modeling import HiddenStateTap, cache_argument, load_model, load_tokenizer, num_layers
from .probe import Probe, load_checkpoint
from .prompting import encode_answer, encode_prompt


class ProbeMismatchError(ValueError):
    """The probe checkpoint cannot be attached to this model."""


@dataclass
class ScoredAnswer:
    text: str  # answer text (generated text is cut at the first newline)
    score: float | None  # P(hallucinated) for the whole answer; None if the answer is empty
    hallucinated: bool | None  # score >= threshold
    threshold: float
    layer: int
    pooling: str
    token_ids: list[int] = field(default_factory=list)  # the scored answer tokens
    tokens: list[str] = field(default_factory=list)
    token_scores: list[float] | None = None  # probe score at each answer token (per_token=True)
    stop_reason: str | None = None  # newline | eos | max_new_tokens (generation only)


class ProbedModel:
    def __init__(self, model, tokenizer, probe: Probe, meta: dict, prompt_format: dict, generation: dict | None = None):
        hidden_size, n_layers = model.config.hidden_size, num_layers(model)
        trained_on = f"trained on {meta.get('model_name', 'an unknown model')}, layer {meta.get('layer')}"
        if probe.input_dim != hidden_size:
            raise ProbeMismatchError(
                f"Probe checkpoint expects hidden size {probe.input_dim} ({trained_on}) but "
                f"{getattr(model.config, '_name_or_path', '') or type(model).__name__} has hidden size {hidden_size}. "
                "Train a probe on this model's activations, or load the model the probe was trained for."
            )
        if not 0 <= int(meta["layer"]) <= n_layers:
            raise ProbeMismatchError(
                f"Probe checkpoint attaches at layer {meta['layer']} ({trained_on}) but this model only has "
                f"layers 0..{n_layers}."
            )
        self.model, self.tokenizer, self.meta = model.eval(), tokenizer, meta
        self.prompt_format = prompt_format
        self.generation = {"max_new_tokens": 48, "do_sample": False, "temperature": 1.0, "top_p": 1.0}
        self.generation.update(generation or {})
        self.layer, self.pooling, self.threshold = int(meta["layer"]), meta["pooling"], float(meta["threshold"])
        self.device = next(model.parameters()).device
        self.probe = probe.to(self.device).eval()
        self.stop_ids = {i for i in (tokenizer.eos_token_id, getattr(model.config, "eos_token_id", None)) if isinstance(i, int)}
        self._cache = cache_argument(model)
        self.tap = HiddenStateTap(model, [self.layer]).attach()

    @classmethod
    def from_config(cls, cfg: dict, checkpoint: str | None = None) -> "ProbedModel":
        probe, meta = load_checkpoint(checkpoint or cfg["probe"]["checkpoint"])
        # Use the prompt format the probe was trained with, so scores stay meaningful.
        prompt_format = meta.get("prompt") or cfg["prompt"]
        return cls(load_model(cfg), load_tokenizer(cfg), probe, meta, prompt_format, cfg.get("generation"))

    def close(self) -> None:
        self.tap.detach()

    # -- probe ---------------------------------------------------------------------------

    def _token_scores(self, hidden: torch.Tensor) -> torch.Tensor:
        """Probe probability at each position of a [n, hidden] tensor."""
        return torch.sigmoid(self.probe(hidden.float()))

    def _answer_score(self, answer_hidden: torch.Tensor) -> float:
        """Score for the whole answer, pooled the way the probe was trained."""
        pooled = answer_hidden[-1] if self.pooling == "last" else answer_hidden.float().mean(dim=0)
        return float(self._token_scores(pooled.unsqueeze(0))[0])

    def _result(self, text, answer_ids, answer_hidden, per_token, stop_reason=None) -> ScoredAnswer:
        score = token_scores = None
        if answer_ids:
            hidden = torch.stack(answer_hidden)
            score = self._answer_score(hidden)
            if per_token:
                token_scores = [float(s) for s in self._token_scores(hidden)]
        return ScoredAnswer(
            text=text,
            score=score,
            hallucinated=None if score is None else score >= self.threshold,
            threshold=self.threshold,
            layer=self.layer,
            pooling=self.pooling,
            token_ids=list(answer_ids),
            tokens=[self.tokenizer.decode([i]) for i in answer_ids],
            token_scores=token_scores,
            stop_reason=stop_reason,
        )

    # -- scoring a given answer --------------------------------------------------------------

    @torch.no_grad()
    def score(self, question: str, answer: str, documents: Sequence[str] = (), instructions=None, per_token=False) -> ScoredAnswer:
        """Score a supplied answer with one forward pass (same tokens as offline extraction)."""
        prompt_ids = encode_prompt(self.tokenizer, self.prompt_format, question, documents, instructions).ids
        answer_ids = encode_answer(self.tokenizer, self.prompt_format, answer)
        self.model.base_model(input_ids=torch.tensor([prompt_ids + answer_ids], device=self.device))  # blocks only, as in extraction
        hidden = self.tap.hidden[self.layer][0, len(prompt_ids) :]
        return self._result(answer.strip(), answer_ids, list(hidden), per_token)

    # -- generation ------------------------------------------------------------------------

    def _pick(self, logits: torch.Tensor, rng: torch.Generator, opts: dict) -> int:
        """Choose the next token: greedy, or temperature / top-p sampling from a seeded generator."""
        if not opts["do_sample"]:
            return int(logits.argmax())
        probs = torch.softmax(logits.float().cpu() / max(opts["temperature"], 1e-6), dim=-1)
        if opts["top_p"] < 1.0:
            sorted_probs, order = probs.sort(descending=True)
            keep = sorted_probs.cumsum(0) - sorted_probs < opts["top_p"]
            probs = torch.zeros_like(probs).scatter(0, order[keep], sorted_probs[keep])
            probs = probs / probs.sum()
        return int(torch.multinomial(probs, 1, generator=rng))

    @torch.no_grad()
    def generate(
        self,
        question: str,
        documents: Sequence[str] = (),
        instructions: str | None = None,
        per_token: bool = False,
        seed: int = 0,
        **overrides,
    ) -> ScoredAnswer:
        """Generate an answer and score it. `overrides` may set max_new_tokens, do_sample, temperature, top_p."""
        opts = {**self.generation, **{k: v for k, v in overrides.items() if v is not None}}
        rng = torch.Generator().manual_seed(seed)
        prompt_ids = encode_prompt(self.tokenizer, self.prompt_format, question, documents, instructions).ids

        out = self.model(input_ids=torch.tensor([prompt_ids], device=self.device), use_cache=True)
        answer_ids, answer_hidden, stop_reason = [], [], "max_new_tokens"
        for _ in range(opts["max_new_tokens"]):
            token_id = self._pick(out.logits[0, -1], rng, opts)
            if token_id in self.stop_ids:
                stop_reason = "eos"
                break
            piece = self.tokenizer.decode([token_id])
            ends_answer = "\n" in piece
            if ends_answer and not piece.split("\n", 1)[0].strip():
                stop_reason = "newline"  # a bare newline is not part of the answer
                break
            # Feeding the token back is what produces its hidden state at the probe's layer.
            out = self.model(
                input_ids=torch.tensor([[token_id]], device=self.device),
                use_cache=True,
                **{self._cache: getattr(out, self._cache)},
            )
            answer_ids.append(token_id)
            answer_hidden.append(self.tap.hidden[self.layer][0, -1])
            if ends_answer:  # e.g. ".\n": the text before the newline still belongs to the answer
                stop_reason = "newline"
                break
        text = self.tokenizer.decode(answer_ids).split("\n", 1)[0].strip()
        return self._result(text, answer_ids, answer_hidden, per_token, stop_reason)
