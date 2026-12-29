"""Rebuild the context tree of a session from its event stream.

The tree is a pure function of the events: the same events always give the same tree,
whether they arrive live or are read back from a saved trace. `static/tree.js` is the
browser's version of this file and must stay in step with it.

Node kinds
    session      the root: one generation session
    prompt       container for the prompt parts
    instructions | document | question | answer_cue
                 prompt parts: leaves that carry their tokens (with probe scores)
    answer       the generated answer (branch "b0")
    branch       a fork: an alternative token was taken and generation continued from it
    clause       a group of generated tokens
    token        one generated token: a leaf
    alternative  a token the model considered but did not take: a collapsed sibling of
                 the token that was taken, not part of any context window

Every node has a stable `id`, a `parent_id`, and `span` = [start, end): its token
positions in the context window of its branch.
"""

from __future__ import annotations

from .tracing import MAIN_BRANCH, aggregate, validate_event

PROMPT_PARTS = ("instructions", "document", "question", "answer_cue")
BRANCH_KINDS = ("answer", "branch")
LEAF_KINDS = PROMPT_PARTS + ("token",)


class ContextTree:
    def __init__(self):
        self.session: dict | None = None  # session metadata (id, model, probe, generation, input)
        self.nodes: dict[str, dict] = {}  # id -> node, in creation order
        self.result: dict | None = None  # outcome of the main branch, set by session_end
        self.last_seq, self.last_t = -1, 0.0

    @classmethod
    def from_events(cls, events) -> "ContextTree":
        tree = cls()
        for event in events:
            tree.apply(event)
        return tree

    # -- building ------------------------------------------------------------------------

    def apply(self, event: dict) -> None:
        validate_event(event)
        if event["seq"] <= self.last_seq:
            raise ValueError(f"Event {event['seq']} arrived after event {self.last_seq}")
        self.last_seq, self.last_t = event["seq"], event["t"]
        kind = event["type"]
        if kind == "session_start":
            self.session = {k: event[k] for k in ("session_id", "created_at", "model", "probe", "generation", "input")}
            self._add(event["root"])
        elif kind == "segment_added":
            self._add(event["node"])
        elif kind == "token_generated":
            node = dict(event["node"])
            alternatives = node.pop("alternatives")
            node["alternatives"] = [alt["id"] for alt in alternatives]
            self._add(node)
            for alt in alternatives:
                self._add(alt)
            self._grow(node)
        elif kind == "node_closed":
            node = self.nodes[event["id"]]
            node.update({k: event[k] for k in ("span", "n_tokens", "score_max", "score_mean", "text")})
            node["span"] = list(node["span"])
            node["closed"] = True
            if "result" in event:
                node["result"] = event["result"]
        elif kind == "session_end":
            root = self.nodes["root"]
            root["span"] = list(event["span"])
            root.update(closed=True, text=self.context_text(), **self.scores("root"))
            self.result = event["result"]

    def _add(self, node: dict) -> None:
        node = dict(node)
        if node["id"] in self.nodes:
            raise ValueError(f"Duplicate node id {node['id']!r}")
        if node["parent_id"] is not None:
            if node["parent_id"] not in self.nodes:
                raise ValueError(f"Node {node['id']!r} arrived before its parent {node['parent_id']!r}")
            self.nodes[node["parent_id"]]["children"].append(node["id"])
        node["span"] = list(node["span"])
        node["children"] = []
        node["closed"] = node["kind"] in ("token", "alternative")
        self.nodes[node["id"]] = node

    def _grow(self, token: dict) -> None:
        """While a branch is being generated, stretch its open ancestors over the new token."""
        end = token["span"][1]
        node = self.nodes[token["parent_id"]]
        while node.get("branch") == token["branch"]:
            node["span"][1] = max(node["span"][1], end)
            node = self.nodes[node["parent_id"]]
        if token["branch"] == MAIN_BRANCH:
            self.nodes["root"]["span"][1] = max(self.nodes["root"]["span"][1], end)

    # -- reading -------------------------------------------------------------------------

    def children(self, node_id: str) -> list[dict]:
        return [self.nodes[c] for c in self.nodes[node_id]["children"]]

    def branches(self) -> list[str]:
        return [n["id"] for n in self.nodes.values() if n["kind"] in BRANCH_KINDS]

    def branch_of(self, node_id: str) -> str:
        """The branch whose context window a node's span refers to (prompt nodes: the main branch)."""
        return self.nodes[node_id].get("branch") or MAIN_BRANCH

    def branch_tokens(self, branch_id: str) -> list[dict]:
        """The token nodes generated on this branch itself, in order."""
        return [n for n in self.nodes.values() if n["kind"] == "token" and n["branch"] == branch_id]

    def context_leaves(self, branch_id: str = MAIN_BRANCH) -> list[dict]:
        """The leaves that make up a branch's context window, in context order.

        For the main branch: the prompt parts, then its tokens. For a fork: everything its
        parent branch had before the fork position, then the fork's own tokens.
        """
        branch = self.nodes.get(branch_id)
        if branch is None:  # nothing generated yet: the context is just the prompt
            return [n for n in self.nodes.values() if n["kind"] in PROMPT_PARTS]
        if branch.get("parent_branch"):
            start = branch["span"][0]
            inherited = [leaf for leaf in self.context_leaves(branch["parent_branch"]) if leaf["span"][1] <= start]
        else:
            inherited = [n for n in self.nodes.values() if n["kind"] in PROMPT_PARTS]
        return inherited + self.branch_tokens(branch_id)

    def context_tokens(self, branch_id: str = MAIN_BRANCH) -> list[dict]:
        """One entry per context position: {position, token_id, text, score, node_id}."""
        tokens = []
        for leaf in self.context_leaves(branch_id):
            if leaf["kind"] == "token":
                tokens.append({k: leaf[k] for k in ("position", "token_id", "text", "score")} | {"node_id": leaf["id"]})
            else:
                tokens.extend(dict(t, node_id=leaf["id"]) for t in leaf["tokens"])
        return tokens

    def context_text(self, branch_id: str = MAIN_BRANCH) -> str:
        return "".join(t["text"] for t in self.context_tokens(branch_id))

    def tokens_in(self, node_id: str) -> list[dict]:
        """The context tokens covered by a node's span, on the node's own branch."""
        node = self.nodes[node_id]
        if node["kind"] == "alternative":
            return []
        start, end = node["span"]
        return [t for t in self.context_tokens(self.branch_of(node_id)) if start <= t["position"] < end]

    def scores(self, node_id: str) -> dict:
        """max / mean of the probe scores of the tokens in a node's span."""
        return aggregate(t["score"] for t in self.tokens_in(node_id))

    def to_dict(self) -> dict:
        """Canonical form for comparing trees: everything except wall-clock metadata."""
        session = {k: v for k, v in (self.session or {}).items() if k not in ("session_id", "created_at")}
        return {"session": session, "nodes": self.nodes, "result": self.result}

    # -- invariants ------------------------------------------------------------------------

    def check(self) -> None:
        """Raise AssertionError unless the tree is well formed (used by tests and after a run)."""
        for node in self.nodes.values():
            parent = node["parent_id"]
            assert (parent is None) == (node["id"] == "root"), f"{node['id']}: bad parent"
            assert parent is None or node["id"] in self.nodes[parent]["children"]
            start, end = node["span"]
            assert 0 <= start <= end, f"{node['id']}: bad span {node['span']}"
        for branch_id in self.branches():
            leaves = self.context_leaves(branch_id)
            position = 0
            for leaf in leaves:  # leaf spans tile the context: no gaps, no overlaps
                assert leaf["kind"] in LEAF_KINDS
                assert leaf["span"][0] == position, f"{branch_id}: gap or overlap at {leaf['id']} {leaf['span']}"
                position = leaf["span"][1]
            tokens = self.context_tokens(branch_id)
            assert [t["position"] for t in tokens] == list(range(position)), f"{branch_id}: positions do not tile"
            assert self.nodes[branch_id]["span"][1] == position
        for node in self.nodes.values():  # a closed parent's scores aggregate the tokens beneath it
            if node["closed"] and node["kind"] not in ("token", "alternative"):
                expected = self.scores(node["id"])
                assert node["n_tokens"] == expected["n_tokens"], node["id"]
                for key in ("score_max", "score_mean"):
                    a, b = node[key], expected[key]
                    assert (a is None and b is None) or abs(a - b) < 1e-9, f"{node['id']}: {key} {a} != {b}"
