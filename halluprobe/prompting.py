"""Turn a question (plus optional instructions and documents) into token ids.

This is the single place where text becomes tokens. Activation extraction and the
inference wrapper both call it, so the probe always sees the format it was trained on.

Each prompt part is tokenized separately and the ids are concatenated. That makes the
token span of every part exact by construction: no token ever straddles two parts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Segment:
    kind: str  # instructions | document | question | answer_cue
    text: str


@dataclass(frozen=True)
class EncodedPrompt:
    ids: list[int]
    # One (kind, text, start, end) per segment; [start, end) are token positions.
    spans: list[tuple[str, str, int, int]]


def build_segments(
    fmt: dict,
    question: str,
    documents: Sequence[str] = (),
    instructions: str | None = None,
) -> list[Segment]:
    """Prompt parts in context order. `instructions=None` falls back to the config value."""
    segments = []
    instructions = fmt.get("instructions", "") if instructions is None else instructions
    if instructions:
        segments.append(Segment("instructions", instructions if instructions.endswith("\n") else instructions + "\n"))
    for document in documents or ():
        segments.append(Segment("document", fmt["document"].format(document=document.strip())))
    segments.append(Segment("question", fmt["question"].format(question=question.strip())))
    segments.append(Segment("answer_cue", fmt["answer_cue"]))
    return segments


def _encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_segments(tokenizer, segments: Sequence[Segment]) -> EncodedPrompt:
    ids: list[int] = []
    spans = []
    for seg in segments:
        seg_ids = _encode(tokenizer, seg.text)
        spans.append((seg.kind, seg.text, len(ids), len(ids) + len(seg_ids)))
        ids.extend(seg_ids)
    return EncodedPrompt(ids, spans)


def encode_prompt(tokenizer, fmt, question, documents=(), instructions=None) -> EncodedPrompt:
    return encode_segments(tokenizer, build_segments(fmt, question, documents, instructions))


def encode_answer(tokenizer, fmt: dict, answer: str) -> list[int]:
    """Token ids of a given answer as it follows the answer cue (used for training data)."""
    return _encode(tokenizer, fmt.get("answer_prefix", " ") + answer.strip())


def encode_example(
    tokenizer,
    fmt: dict,
    question: str,
    answer: str,
    documents: Sequence[str] = (),
    max_tokens: int | None = None,
) -> tuple[list[int], int]:
    """Return (ids, answer_start): the answer tokens are exactly ids[answer_start:].

    If the example is longer than `max_tokens`, the prompt is truncated from the left so
    the answer and the text nearest to it are kept.
    """
    prompt_ids = encode_prompt(tokenizer, fmt, question, documents).ids
    answer_ids = encode_answer(tokenizer, fmt, answer)
    if not answer_ids:
        raise ValueError(f"Answer {answer!r} produced no tokens")
    if max_tokens is not None and len(prompt_ids) + len(answer_ids) > max_tokens:
        answer_ids = answer_ids[: max(1, max_tokens - 1)]
        prompt_ids = prompt_ids[len(prompt_ids) - (max_tokens - len(answer_ids)) :]
    return prompt_ids + answer_ids, len(prompt_ids)
