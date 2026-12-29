"""Phase 2: the event stream, the tree rebuilt from it, replay, forking, and non-interference."""

import copy

import pytest

from conftest import script
from halluprobe.tracing import EVENT_TYPES, MAIN_BRANCH, read_trace, validate_event
from halluprobe.tree import ContextTree

QUESTION = "Who wrote Hamlet?"
SAMPLING = {"do_sample": True, "temperature": 1.3, "top_p": 0.95, "max_new_tokens": 12}


def traced(probed, seed=3, question=QUESTION, **kwargs):
    """Run a traced generation; return (answer, live events)."""
    events = []
    answer = probed.generate(question, seed=seed, per_token=True, on_event=events.append, **{**SAMPLING, **kwargs})
    return answer, events


def long_run(probed, **kwargs):
    """A traced run with at least four answer tokens, so there is something to group and fork."""
    for seed in range(40):
        answer, events = traced(probed, seed=seed, **kwargs)
        if len(answer.token_ids) >= 4:
            return answer, events
    raise AssertionError("no seed produced a long enough answer")


def test_events_follow_the_schema(probed):
    _, events = long_run(probed)
    for event in events:
        validate_event(event)
    assert {e["type"] for e in events} == set(EVENT_TYPES)
    assert [e["seq"] for e in events] == list(range(len(events)))
    assert events[0]["type"] == "session_start" and events[-1]["type"] == "session_end"
    assert all(a["t"] <= b["t"] for a, b in zip(events, events[1:]))
    assert len({e["session_id"] for e in events}) == 1
    with pytest.raises(ValueError):
        validate_event({k: v for k, v in events[0].items() if k != "probe"})
    with pytest.raises(ValueError):
        validate_event(dict(events[0], type="something_else"))


def test_same_seed_rebuilds_the_same_tree_every_time(probed):
    _, first = traced(probed, seed=11)
    _, second = traced(probed, seed=11)
    tree_a, tree_b = ContextTree.from_events(first), ContextTree.from_events(second)
    assert tree_a.to_dict() == tree_b.to_dict()
    # Rebuilding from the very same events is, of course, also stable.
    assert ContextTree.from_events(first).to_dict() == tree_a.to_dict()
    # ...and a different seed gives a different tree, so the comparison is not vacuous.
    assert any(ContextTree.from_events(traced(probed, seed=s)[1]).to_dict() != tree_a.to_dict() for s in (12, 13, 14))


def test_every_context_token_belongs_to_exactly_one_leaf(probed):
    answer, events = long_run(probed)
    tree = ContextTree.from_events(events)
    leaves = tree.context_leaves(MAIN_BRANCH)
    context_length = tree.nodes["root"]["span"][1]
    owners = {position: [] for position in range(context_length)}
    for leaf in leaves:
        assert not tree.nodes[leaf["id"]]["children"] or all(
            tree.nodes[c]["kind"] in ("alternative", "branch") for c in tree.nodes[leaf["id"]]["children"]
        )
        for position in range(*leaf["span"]):
            owners[position].append(leaf["id"])
    assert all(len(ids) == 1 for ids in owners.values()), "a token has no leaf, or more than one"
    # The context really is the prompt followed by the generated tokens.
    prompt_length = tree.nodes["prompt"]["span"][1]
    assert context_length == prompt_length + len(answer.token_ids)
    assert [t["token_id"] for t in tree.context_tokens()][prompt_length:] == answer.token_ids


def test_token_spans_tile_the_context_without_gaps_or_overlaps(probed):
    _, events = long_run(probed)
    tree = ContextTree.from_events(events)
    position = 0
    for leaf in tree.context_leaves(MAIN_BRANCH):
        start, end = leaf["span"]
        assert start == position and end > start
        position = end
    assert position == tree.nodes["root"]["span"][1]
    # Parents cover exactly the union of their in-context children.
    for node in tree.nodes.values():
        kids = [c for c in tree.children(node["id"]) if c["kind"] not in ("alternative", "branch")]
        if kids:
            assert node["span"] == [kids[0]["span"][0], kids[-1]["span"][1]], node["id"]
            assert all(a["span"][1] == b["span"][0] for a, b in zip(kids, kids[1:])), node["id"]
    tree.check()


def test_replayed_trace_gives_the_identical_tree(probed):
    answer, live = long_run(probed)
    saved = read_trace(answer.trace_path)
    assert saved == live  # the file holds exactly what was streamed
    assert ContextTree.from_events(saved).to_dict() == ContextTree.from_events(live).to_dict()
    # Applying events one by one (as the GUI does during replay) ends in the same tree.
    incremental = ContextTree()
    for event in saved:
        incremental.apply(event)
    assert incremental.to_dict() == ContextTree.from_events(live).to_dict()


@pytest.mark.parametrize("options", [{"do_sample": False}, SAMPLING, dict(SAMPLING, temperature=0.7, top_p=0.5)])
def test_output_is_identical_with_tracing_on_and_off(probed, options):
    for seed in range(6):
        plain = probed.generate(QUESTION, seed=seed, per_token=True, **options)
        with_trace, events = traced(probed, seed=seed, **options)
        assert with_trace.token_ids == plain.token_ids
        assert with_trace.text == plain.text
        assert with_trace.stop_reason == plain.stop_reason
        assert with_trace.score == plain.score and with_trace.token_scores == plain.token_scores
        assert plain.session_id is None and with_trace.session_id == events[0]["session_id"]


def test_token_nodes_record_what_the_model_considered(probed):
    answer, events = long_run(probed, do_sample=False)
    tree = ContextTree.from_events(events)
    tokens = tree.branch_tokens(MAIN_BRANCH)
    assert [t["token_id"] for t in tokens] == answer.token_ids
    assert [t["score"] for t in tokens] == pytest.approx(answer.token_scores)
    prompt_length = tree.nodes["prompt"]["span"][1]
    for offset, token in enumerate(tokens):
        assert token["position"] == prompt_length + offset and token["span"] == [token["position"], token["position"] + 1]
        assert token["text"] == probed.tokenizer.decode([token["token_id"]])
        assert token["layer"] == probed.layer
        assert token["rank"] == 0  # greedy decoding takes the most likely token
        alternatives = [tree.nodes[a] for a in token["alternatives"]]
        assert len(alternatives) == probed.tracing["top_k_alternatives"]
        assert all(a["parent_id"] == token["parent_id"] and a["kind"] == "alternative" for a in alternatives)  # siblings
        assert all(a["token_id"] != token["token_id"] for a in alternatives)
        probabilities = [a["prob"] for a in alternatives]
        assert probabilities == sorted(probabilities, reverse=True) and probabilities[0] <= token["prob"]
        assert 0 < token["prob"] + sum(probabilities) <= 1 + 1e-6


def test_parent_scores_aggregate_their_children(probed):
    undo = script(probed, " Yes, the big capital city of France. It is")
    try:
        _, events = traced(probed, do_sample=False, max_new_tokens=60)
    finally:
        undo()
    tree = ContextTree.from_events(events)
    clauses = [n for n in tree.nodes.values() if n["kind"] == "clause"]
    assert [c["text"] for c in clauses][:2] == [" Yes,", " the b"]  # closes at punctuation, or after 6 tokens
    for clause in clauses:
        scores = [t["score"] for t in tree.children(clause["id"]) if t["kind"] == "token"]
        assert clause["score_max"] == pytest.approx(max(scores))
        assert clause["score_mean"] == pytest.approx(sum(scores) / len(scores))
        assert clause["n_tokens"] == len(scores) <= 6
    answer = tree.nodes[MAIN_BRANCH]
    all_scores = [t["score"] for t in tree.branch_tokens(MAIN_BRANCH)]
    assert answer["score_max"] == pytest.approx(max(all_scores))
    assert answer["score_mean"] == pytest.approx(sum(all_scores) / len(all_scores))
    assert answer["result"]["score"] == pytest.approx(all_scores[-1])  # last-token pooling
    for part in tree.children("prompt"):
        scores = [t["score"] for t in part["tokens"]]
        assert part["score_max"] == pytest.approx(max(scores)) and part["n_tokens"] == len(scores)
    tree.check()


def test_prompt_is_split_into_its_parts(probed):
    events = []
    probed.generate("Who?", documents=["Doc one.", "Doc two."], instructions="Answer briefly.", on_event=events.append)
    tree = ContextTree.from_events(events)
    assert [n["kind"] for n in tree.children("root")] == ["prompt", "answer"]
    parts = tree.children("prompt")
    assert [p["kind"] for p in parts] == ["instructions", "document", "document", "question", "answer_cue"]
    assert "".join(p["text"] for p in parts) == "Answer briefly.\nDocument: Doc one.\nDocument: Doc two.\nQuestion: Who?\nAnswer:"
    assert tree.context_text().startswith("Answer briefly.\nDocument: Doc one.")
    for part in parts:  # the span of a part selects exactly its text in the context
        selected = "".join(t["text"] for t in tree.tokens_in(part["id"]))
        assert selected == part["text"]
    tree.check()


def test_fork_adds_a_branch_under_the_same_parent_and_keeps_the_old_one(probed):
    answer, events = long_run(probed)
    tree = ContextTree.from_events(events)
    before = copy.deepcopy(tree.to_dict()["nodes"])
    token = tree.branch_tokens(MAIN_BRANCH)[2]
    alternative = next(tree.nodes[a] for a in token["alternatives"] if not tree.nodes[a]["stops"])

    fork_events = []
    forked = probed.fork(tree, alternative["id"], on_event=fork_events.append)
    for event in fork_events:
        tree.apply(event)

    branch = tree.nodes["b1"]
    assert (branch["kind"], branch["parent_id"]) == ("branch", token["parent_id"])  # same parent as the token
    assert branch["forked_from"] == {"token": token["id"], "alternative": alternative["id"]}
    assert branch["span"][0] == token["position"]
    first = tree.branch_tokens("b1")[0]
    assert (first["token_id"], first["position"]) == (alternative["token_id"], token["position"])
    assert first["prob"] == pytest.approx(alternative["prob"], abs=1e-5)

    # The old branch is untouched, apart from its clause gaining a new child.
    for node_id, old in before.items():
        new = tree.nodes[node_id]
        assert {k: v for k, v in new.items() if k != "children"} == {k: v for k, v in old.items() if k != "children"}
    assert [t["token_id"] for t in tree.branch_tokens(MAIN_BRANCH)] == answer.token_ids

    # The fork's context: the old context up to the fork point, then its own tokens.
    old_ids = [t["token_id"] for t in tree.context_tokens(MAIN_BRANCH)]
    new_ids = [t["token_id"] for t in tree.context_tokens("b1")]
    assert new_ids[: token["position"]] == old_ids[: token["position"]]
    assert new_ids[token["position"]] == alternative["token_id"] != old_ids[token["position"]]
    prompt_length = tree.nodes["prompt"]["span"][1]
    assert new_ids[prompt_length:] == forked.token_ids
    assert forked.branch == "b1" and branch["result"]["score"] == pytest.approx(forked.score)
    tree.check()  # both branches tile their own context

    # The fork was appended to the same trace file, and replaying it gives the same tree.
    saved = read_trace(answer.trace_path)
    assert saved == events + fork_events
    assert ContextTree.from_events(saved).to_dict() == tree.to_dict()


def test_forks_can_be_forked_and_are_reproducible(probed):
    answer, events = long_run(probed)
    tree = ContextTree.from_events(events)
    token = tree.branch_tokens(MAIN_BRANCH)[1]
    alternative = next(a for a in token["alternatives"] if not tree.nodes[a]["stops"])

    first = probed.fork(tree, alternative)
    tree = ContextTree.from_events(read_trace(answer.trace_path))
    again = probed.fork(tree, alternative)  # same alternative again: same seed rule, different branch id
    tree = ContextTree.from_events(read_trace(answer.trace_path))
    assert (first.branch, again.branch) == ("b1", "b2")
    assert tree.nodes["b1"]["span"] == tree.nodes["b2"]["span"]

    inner = tree.branch_tokens("b1")
    if len(inner) >= 2:  # fork the fork
        inner_alt = next(a for a in inner[1]["alternatives"] if not tree.nodes[a]["stops"])
        probed.fork(tree, inner_alt)
        tree = ContextTree.from_events(read_trace(answer.trace_path))
        assert tree.nodes["b3"]["parent_branch"] == "b1"
        ids = [t["token_id"] for t in tree.context_tokens("b3")]
        assert ids[: inner[1]["position"]] == [t["token_id"] for t in tree.context_tokens("b1")][: inner[1]["position"]]
    tree.check()


def test_fork_rejects_bad_requests(probed):
    answer, events = long_run(probed)
    tree = ContextTree.from_events(events)
    with pytest.raises(ValueError, match="not an alternative"):
        probed.fork(tree, tree.branch_tokens(MAIN_BRANCH)[0]["id"])
    with pytest.raises(ValueError, match="not an alternative"):
        probed.fork(tree, "b0.t999.a1")
    alternative = tree.branch_tokens(MAIN_BRANCH)[0]["alternatives"][0]
    tree.session["probe"]["layer"] = 1
    with pytest.raises(ValueError, match="layer"):
        probed.fork(tree, alternative)


def test_stopping_token_is_reported_but_not_part_of_the_context(probed):
    undo = script(probed, " Paris\nQuestion: next?")
    try:
        answer, events = traced(probed, do_sample=False)
    finally:
        undo()
    tree = ContextTree.from_events(events)
    result = tree.result
    assert (result["text"], result["stop_reason"], result["stop_token"]["text"]) == ("Paris", "newline", "\n")
    assert 0 < result["stop_token"]["prob"] < 1
    assert "".join(t["text"] for t in tree.branch_tokens(MAIN_BRANCH)) == " Paris"
    assert tree.context_text() == "Question: Who wrote Hamlet?\nAnswer: Paris"
    tree.check()


def test_empty_answer_still_makes_a_valid_tree(probed):
    undo = script(probed, "\n")
    try:
        answer, events = traced(probed, do_sample=False)
    finally:
        undo()
    tree = ContextTree.from_events(events)
    assert answer.score is None and tree.result["score"] is None
    assert tree.nodes[MAIN_BRANCH]["n_tokens"] == 0 and tree.nodes[MAIN_BRANCH]["score_max"] is None
    assert tree.nodes["root"]["span"] == tree.nodes["prompt"]["span"]
    tree.check()


def test_tree_rejects_out_of_order_events(probed):
    _, events = long_run(probed)
    with pytest.raises(ValueError):
        ContextTree.from_events(events + [events[3]])  # a repeated event
    with pytest.raises(ValueError, match="before its parent"):
        ContextTree.from_events([events[0]] + [e for e in events if e["type"] == "token_generated"][:1])
