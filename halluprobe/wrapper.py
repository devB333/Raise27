"""The frozen base model with a trained probe attached, and optional tracing.

`ProbedModel` loads a base model and a probe checkpoint, registers a forward hook at the
probe's layer, and returns a hallucination score alongside the generated text.

The base model is not tuned for Q&A, so generation stops at the first newline or EOS and
only the answer tokens are scored.

Tracing (phase 2): pass `trace=True` and/or `on_event=callback` to `generate()` and the
session is emitted as a stream of structured events (see docs/EVENTS.md) and written to
runs/traces/<session_id>.jsonl. Tracing only reads values the model already computed, so
the generated tokens are identical with tracing on or off. `fork()` regenerates from an
alternative token as a new branch of an existing session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch

from .modeling import HiddenStateTap, cache_argument, load_model, load_tokenizer, num_layers
from .probe import Probe, load_checkpoint
from .prompting import encode_answer, encode_prompt
from .tracing import MAIN_BRANCH, JsonlSink, Tracer, new_session_id, trace_path

GENERATION_DEFAULTS = {"max_new_tokens": 48, "do_sample": False, "temperature": 1.0, "top_p": 1.0}
TRACING_DEFAULTS = {"dir": "runs/traces", "top_k_alternatives": 5, "clause_max_tokens": 12}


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
    session_id: str | None = None  # set when the generation was traced
    trace_path: str | None = None
    branch: str | None = None


class ProbedModel:
    def __init__(
        self,
        model,
        tokenizer,
        probe: Probe,
        meta: dict,
        prompt_format: dict,
        generation: dict | None = None,
        tracing: dict | None = None,
    ):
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
        self.generation = {**GENERATION_DEFAULTS, **(generation or {})}
        self.tracing = {**TRACING_DEFAULTS, **(tracing or {})}
        self.layer, self.pooling, self.threshold = int(meta["layer"]), meta["pooling"], float(meta["threshold"])
        self.model_name = meta.get("model_name") or getattr(model.config, "_name_or_path", "") or type(model).__name__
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
        return cls(load_model(cfg), load_tokenizer(cfg), probe, meta, prompt_format, cfg.get("generation"), cfg.get("tracing"))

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

    def _stop_kind(self, token_id: int) -> tuple[str | None, str]:
        """Classify a candidate token. Returns (kind, text) where kind is

        "eos"      end of sequence: generation stops, the token is not part of the answer
        "newline"  a bare newline: generation stops, the token is not part of the answer
        "final"    text followed by a newline (e.g. ".\\n"): the last token of the answer
        None       an ordinary answer token
        """
        if token_id in self.stop_ids:
            return "eos", self.tokenizer.decode([token_id])
        piece = self.tokenizer.decode([token_id])
        if "\n" not in piece:
            return None, piece
        return ("final" if piece.split("\n", 1)[0].strip() else "newline"), piece

    def _considered(self, logits: torch.Tensor, token_id: int) -> dict:
        """What the model considered at this step: the taken token's probability and rank, and
        the top-k tokens it did not take. Probabilities are the model's own next-token
        distribution (before temperature / top-p). Read-only: it never touches the sampler."""
        probs = torch.softmax(logits.float(), dim=-1)
        k = int(self.tracing["top_k_alternatives"])
        top_probs, top_ids = probs.topk(min(k + 1, probs.numel()))
        alternatives = []
        for rank, (p, i) in enumerate(zip(top_probs.tolist(), top_ids.tolist())):
            if i != token_id and len(alternatives) < k:
                kind, text = self._stop_kind(i)
                alternatives.append({"rank": rank, "token_id": i, "text": text, "prob": p, "stops": kind in ("eos", "newline")})
        return {"prob": float(probs[token_id]), "rank": int((probs > probs[token_id]).sum()), "alternatives": alternatives}

    @torch.no_grad()
    def _decode(
        self,
        context_ids: list[int],
        n_prompt: int,
        opts: dict,
        rng: torch.Generator,
        per_token: bool = False,
        tracer: Tracer | None = None,
        on_context: Callable | None = None,
        forced_first: int | None = None,
    ) -> tuple[ScoredAnswer, dict | None]:
        """Run the model over the context, then generate until a newline, EOS or the token limit.

        `context_ids` is the prompt plus any answer tokens that are already fixed (a fork's
        prefix). `forced_first` makes the first new token a given one (the fork's alternative).
        Returns the scored answer and, when generation stopped on a token that is not part of
        the answer, that token's details.
        """
        out = self.model(input_ids=torch.tensor([context_ids], device=self.device), use_cache=True)
        context_hidden = self.tap.hidden[self.layer][0]
        if on_context is not None:
            on_context(context_hidden)
        answer_ids, answer_hidden = list(context_ids[n_prompt:]), list(context_hidden[n_prompt:])
        stop_reason, stop_token = "max_new_tokens", None
        for step in range(max(1, opts["max_new_tokens"] - len(answer_ids))):
            logits = out.logits[0, -1]
            token_id = forced_first if step == 0 and forced_first is not None else self._pick(logits, rng, opts)
            considered = self._considered(logits, token_id) if tracer is not None else None
            kind, piece = self._stop_kind(token_id)
            if kind in ("eos", "newline"):
                stop_reason = kind
                if considered is not None:
                    stop_token = {"token_id": token_id, "text": piece, "prob": considered["prob"], "rank": considered["rank"]}
                break
            # Feeding the token back is what produces its hidden state at the probe's layer.
            out = self.model(
                input_ids=torch.tensor([[token_id]], device=self.device),
                use_cache=True,
                **{self._cache: getattr(out, self._cache)},
            )
            hidden = self.tap.hidden[self.layer][0, -1]
            answer_ids.append(token_id)
            answer_hidden.append(hidden)
            if tracer is not None:
                tracer.token(token_id, piece, score=float(self._token_scores(hidden.unsqueeze(0))[0]), **considered)
            if kind == "final":  # e.g. ".\n": the text before the newline still belongs to the answer
                stop_reason = "newline"
                break
        text = self.tokenizer.decode(answer_ids).split("\n", 1)[0].strip()
        return self._result(text, answer_ids, answer_hidden, per_token, stop_reason), stop_token

    def _sinks(self, session_id: str, on_event: Callable | None):
        file_sink = JsonlSink(trace_path(self.tracing["dir"], session_id))
        return file_sink, [file_sink] + ([on_event] if on_event is not None else [])

    def _branch_result(self, answer: ScoredAnswer, branch: str, stop_token: dict | None) -> dict:
        return {
            "branch": branch,
            "text": answer.text,
            "score": answer.score,
            "hallucinated": answer.hallucinated,
            "threshold": self.threshold,
            "pooling": self.pooling,
            "layer": self.layer,
            "n_tokens": len(answer.token_ids),
            "stop_reason": answer.stop_reason,
            "stop_token": stop_token,
        }

    def generate(
        self,
        question: str,
        documents: Sequence[str] = (),
        instructions: str | None = None,
        per_token: bool = False,
        seed: int = 0,
        trace: bool = False,
        on_event: Callable[[dict], None] | None = None,
        **overrides,
    ) -> ScoredAnswer:
        """Generate an answer and score it.

        `overrides` may set max_new_tokens, do_sample, temperature, top_p. With `trace=True`
        or an `on_event` callback the session is traced (events to the callback and to a
        JSONL file under the trace directory).
        """
        opts = {**self.generation, **{k: v for k, v in overrides.items() if v is not None}}
        rng = torch.Generator().manual_seed(seed)
        prompt = encode_prompt(self.tokenizer, self.prompt_format, question, documents, instructions)
        if not (trace or on_event is not None):
            return self._decode(prompt.ids, len(prompt.ids), opts, rng, per_token)[0]

        session_id = new_session_id()
        file_sink, sinks = self._sinks(session_id, on_event)
        tracer = Tracer(session_id, sinks, self.layer, self.tracing["clause_max_tokens"])
        try:
            tracer.session_start(
                model=self.model_name,
                probe={"layer": self.layer, "pooling": self.pooling, "threshold": self.threshold, "arch": self.probe.arch},
                generation={**{k: opts[k] for k in GENERATION_DEFAULTS}, "seed": seed, "top_k_alternatives": self.tracing["top_k_alternatives"]},
                input_={"question": question, "documents": list(documents or ()), "instructions": instructions},
            )

            def on_context(hidden):
                texts = [self.tokenizer.decode([i]) for i in prompt.ids]
                tracer.prompt(prompt.spans, prompt.ids, texts, self._token_scores(hidden).tolist())
                tracer.open_branch(MAIN_BRANCH, parent_id="root", start=len(prompt.ids))

            answer, stop_token = self._decode(prompt.ids, len(prompt.ids), opts, rng, per_token, tracer, on_context)
            result = self._branch_result(answer, MAIN_BRANCH, stop_token)
            tracer.close_branch(result)
            tracer.session_end(result, len(prompt.ids) + len(answer.token_ids))
        finally:
            file_sink.close()
        answer.session_id, answer.trace_path, answer.branch = session_id, str(file_sink.path), MAIN_BRANCH
        return answer

    def fork(self, tree, alternative_id: str, on_event: Callable[[dict], None] | None = None, per_token: bool = False) -> ScoredAnswer:
        """Take an alternative token instead of the one that was generated and continue from there.

        `tree` is the session's `ContextTree` (rebuilt from its trace). The new branch hangs
        under the same parent as the token it replaces; the original branch is kept. The
        fork's events are appended to the session's trace file.
        """
        alt = tree.nodes.get(alternative_id)
        if alt is None or alt["kind"] != "alternative":
            raise ValueError(f"{alternative_id!r} is not an alternative token of this session")
        session = tree.session
        if session["model"] != self.model_name or session["probe"]["layer"] != self.layer:
            raise ValueError(
                f"Session {session['session_id']} was traced with {session['model']} at layer {session['probe']['layer']}; "
                f"this model is {self.model_name} with the probe at layer {self.layer}."
            )
        path = trace_path(self.tracing["dir"], session["session_id"])
        if not path.exists():
            raise FileNotFoundError(f"Trace file {path} not found: cannot append a fork to it")

        position, parent_branch = alt["position"], alt["branch"]
        context_ids = [t["token_id"] for t in tree.context_tokens(parent_branch) if t["position"] < position]
        n_prompt = tree.nodes["prompt"]["span"][1]
        branch_index = len(tree.branches())
        branch_id = f"b{branch_index}"
        opts = {k: session["generation"][k] for k in GENERATION_DEFAULTS}
        rng = torch.Generator().manual_seed(session["generation"]["seed"] + branch_index)

        file_sink = JsonlSink(path)
        sinks = [file_sink] + ([on_event] if on_event is not None else [])
        tracer = Tracer(session["session_id"], sinks, self.layer, self.tracing["clause_max_tokens"], seq=tree.last_seq + 1, t_offset=tree.last_t)
        try:
            tracer.open_branch(
                branch_id,
                parent_id=alt["parent_id"],
                start=position,
                parent_branch=parent_branch,
                forked_from={"token": alt["alternative_of"], "alternative": alternative_id},
            )
            answer, stop_token = self._decode(context_ids, n_prompt, opts, rng, per_token, tracer, forced_first=alt["token_id"])
            tracer.close_branch(self._branch_result(answer, branch_id, stop_token))
        finally:
            file_sink.close()
        answer.session_id, answer.trace_path, answer.branch = session["session_id"], str(path), branch_id
        return answer
