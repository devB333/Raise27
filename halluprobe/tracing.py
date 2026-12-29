"""Structured trace events for a generation session.

The wrapper (`ProbedModel`) drives a `Tracer`; the tracer turns what happened into a flat
stream of JSON-serializable events and hands each one to its sinks (a JSONL file, a
WebSocket queue, a list in tests). Nothing here knows about the GUI: consumers rebuild
the context tree from the events alone (`halluprobe.tree.ContextTree` in Python,
`static/tree.js` in the browser).

The schema is documented in docs/EVENTS.md; `validate_event` enforces its required fields.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import resolve_path

SCHEMA_VERSION = 1
MAIN_BRANCH = "b0"
CLAUSE_END = (",", ";", ":", ".", "!", "?")

# Required payload fields per event type (every event also has v, type, seq, t, session_id).
REQUIRED = {
    "session_start": ("created_at", "model", "probe", "generation", "input", "root"),
    "segment_added": ("node",),
    "token_generated": ("node",),
    "node_closed": ("id", "span", "n_tokens", "score_max", "score_mean", "text"),
    "session_end": ("span", "result"),
}
EVENT_TYPES = tuple(REQUIRED)
NODE_FIELDS = ("id", "parent_id", "kind", "span")
TOKEN_FIELDS = NODE_FIELDS + ("branch", "position", "token_id", "text", "prob", "rank", "score", "layer", "alternatives")


def validate_event(event: dict) -> dict:
    """Raise ValueError unless `event` has the fields the schema requires."""
    for key in ("v", "type", "seq", "t", "session_id"):
        if key not in event:
            raise ValueError(f"Event is missing {key!r}: {event}")
    if event["v"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported event schema version {event['v']!r}")
    if event["type"] not in REQUIRED:
        raise ValueError(f"Unknown event type {event['type']!r}")
    missing = [k for k in REQUIRED[event["type"]] if k not in event]
    if event["type"] in ("segment_added", "token_generated") and not missing:
        fields = TOKEN_FIELDS if event["type"] == "token_generated" else NODE_FIELDS
        missing = [f"node.{k}" for k in fields if k not in event["node"]]
    if missing:
        raise ValueError(f"{event['type']} event is missing {missing}")
    return event


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def trace_path(trace_dir, session_id: str) -> Path:
    return resolve_path(trace_dir) / f"{session_id}.jsonl"


class JsonlSink:
    """Appends each event to runs/traces/<session_id>.jsonl as it happens."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")

    def __call__(self, event: dict) -> None:
        self._file.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def read_trace(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def aggregate(scores) -> dict:
    """A parent's score is the max and the mean of the token scores beneath it."""
    scores = list(scores)
    if not scores:
        return {"n_tokens": 0, "score_max": None, "score_mean": None}
    return {"n_tokens": len(scores), "score_max": max(scores), "score_mean": sum(scores) / len(scores)}


class Tracer:
    """Builds the event stream for one generation pass (a new session, or a fork of one)."""

    def __init__(self, session_id: str, sinks, layer: int, clause_max_tokens: int = 12, seq: int = 0, t_offset: float = 0.0):
        self.session_id, self.sinks, self.layer = session_id, list(sinks), layer
        self.clause_max_tokens = clause_max_tokens
        self.seq, self.t_offset, self._t0 = seq, t_offset, time.monotonic()
        self._branch = None  # the branch being generated
        self._clause = None  # the clause being filled, if any

    def emit(self, type_: str, **payload) -> dict:
        event = {
            "v": SCHEMA_VERSION,
            "type": type_,
            "seq": self.seq,
            "t": round(self.t_offset + time.monotonic() - self._t0, 4),
            "session_id": self.session_id,
            **payload,
        }
        self.seq += 1
        for sink in self.sinks:
            sink(event)
        return event

    # -- session and prompt ------------------------------------------------------------------

    def session_start(self, model: str, probe: dict, generation: dict, input_: dict) -> None:
        self.emit(
            "session_start",
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            model=model,
            probe=probe,
            generation=generation,
            input=input_,
            root={"id": "root", "parent_id": None, "kind": "session", "span": [0, 0]},
        )

    def prompt(self, spans, token_ids, token_texts, scores) -> None:
        """One leaf node per prompt part, each carrying its tokens and their probe scores."""
        self.emit("segment_added", node={"id": "prompt", "parent_id": "root", "kind": "prompt", "span": [0, 0]})
        for index, (kind, text, start, end) in enumerate(spans):
            tokens = [
                {"position": p, "token_id": token_ids[p], "text": token_texts[p], "score": scores[p]}
                for p in range(start, end)
            ]
            node_id = f"prompt.s{index}"
            node = {"id": node_id, "parent_id": "prompt", "kind": kind, "span": [start, end], "text": text, "layer": self.layer, "tokens": tokens}
            self.emit("segment_added", node=node)
            self.emit("node_closed", id=node_id, span=[start, end], text=text, **aggregate(scores[start:end]))
        text = "".join(span[1] for span in spans)
        self.emit("node_closed", id="prompt", span=[0, len(token_ids)], text=text, **aggregate(scores))

    # -- branches, clauses, tokens -----------------------------------------------------------

    def open_branch(self, branch_id: str, parent_id: str, start: int, parent_branch=None, forked_from=None) -> None:
        node = {
            "id": branch_id,
            "parent_id": parent_id,
            "kind": "answer" if forked_from is None else "branch",
            "branch": branch_id,
            "span": [start, start],
            "parent_branch": parent_branch,
            "forked_from": forked_from,
        }
        self._branch = {"id": branch_id, "start": start, "end": start, "scores": [], "texts": [], "clauses": 0}
        self.emit("segment_added", node=node)

    def token(self, token_id: int, text: str, prob: float, rank: int, score: float, alternatives: list[dict]) -> None:
        """A generated token joined the context. `alternatives` are the top-k tokens not taken."""
        branch = self._branch
        position = branch["end"]
        if self._clause is None:
            clause_id = f"{branch['id']}.c{branch['clauses']}"
            branch["clauses"] += 1
            self._clause = {"id": clause_id, "start": position, "scores": [], "texts": []}
            self.emit(
                "segment_added",
                node={"id": clause_id, "parent_id": branch["id"], "kind": "clause", "branch": branch["id"], "span": [position, position]},
            )
        clause = self._clause
        token_node_id = f"{branch['id']}.t{position}"
        node = {
            "id": token_node_id,
            "parent_id": clause["id"],
            "kind": "token",
            "branch": branch["id"],
            "span": [position, position + 1],
            "position": position,
            "token_id": token_id,
            "text": text,
            "prob": prob,
            "rank": rank,
            "score": score,
            "layer": self.layer,
            "alternatives": [
                {
                    "id": f"{token_node_id}.a{alt['rank']}",
                    "parent_id": clause["id"],  # a sibling of the token that was taken
                    "kind": "alternative",
                    "branch": branch["id"],
                    "alternative_of": token_node_id,
                    "span": [position, position + 1],
                    "position": position,
                    **alt,
                }
                for alt in alternatives
            ],
        }
        self.emit("token_generated", node=node)
        for group in (branch, clause):
            group["scores"].append(score)
            group["texts"].append(text)
        branch["end"] = position + 1
        if text.rstrip().endswith(CLAUSE_END) or len(clause["scores"]) >= self.clause_max_tokens:
            self._close_clause()

    def _close_clause(self) -> None:
        clause, self._clause = self._clause, None
        if clause is not None:
            end = clause["start"] + len(clause["scores"])
            self.emit("node_closed", id=clause["id"], span=[clause["start"], end], text="".join(clause["texts"]), **aggregate(clause["scores"]))

    def close_branch(self, result: dict) -> None:
        """`result` is the branch's outcome: text, pooled probe score, stop reason, ..."""
        self._close_clause()
        branch = self._branch
        self.emit(
            "node_closed",
            id=branch["id"],
            span=[branch["start"], branch["end"]],
            text="".join(branch["texts"]),
            result=result,
            **aggregate(branch["scores"]),
        )

    def session_end(self, result: dict, context_length: int) -> None:
        self.emit("session_end", span=[0, context_length], result=result)
