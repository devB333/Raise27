"""Phase 2: the FastAPI server, and the browser's tree logic against Python's."""

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from halluprobe.server import create_app
from halluprobe.tracing import read_trace
from halluprobe.tree import ContextTree

QUESTION = "Who wrote Hamlet?"
OPTIONS = {"do_sample": True, "temperature": 1.3, "top_p": 0.95, "max_new_tokens": 12}
STATIC = Path(__file__).resolve().parent.parent / "halluprobe" / "static"


def collect(ws):
    """Read server messages until the current action is done. Returns (events, done message)."""
    events = []
    while True:
        message = ws.receive_json()
        if message["kind"] == "event":
            events.append(message["event"])
        elif message["kind"] == "done":
            return events, message
        else:
            raise AssertionError(message)


def long_session(ws):
    for seed in range(40):
        ws.send_json({"action": "generate", "question": QUESTION, "seed": seed, **OPTIONS})
        events, done = collect(ws)
        if sum(e["type"] == "token_generated" for e in events) >= 4:
            return seed, events, done
    raise AssertionError("no seed produced a long enough answer")


def test_live_session_replay_and_fork_over_the_websocket(cfg, probed):
    client = TestClient(create_app(cfg, probed))
    with client.websocket_connect("/ws") as ws:
        seed, live, done = long_session(ws)
        session_id = done["session_id"]
        assert done["source"] == "live" and session_id == live[0]["session_id"]
        tree = ContextTree.from_events(live)
        tree.check()

        # The server streams exactly what the wrapper emits and what lands in the trace file.
        assert client.get(f"/api/traces/{session_id}").json() == live
        direct_events = []
        probed.generate(QUESTION, seed=seed, on_event=direct_events.append, **OPTIONS)
        assert ContextTree.from_events(direct_events).to_dict() == tree.to_dict()

        # A replay is the same events through the same channel.
        ws.send_json({"action": "replay", "session_id": session_id, "speed": 0})
        replayed, done = collect(ws)
        assert done == {"kind": "done", "source": "replay", "session_id": session_id}
        assert replayed == live
        assert ContextTree.from_events(replayed).to_dict() == tree.to_dict()

        # Paced replay with the speed changed on the fly still delivers everything in order.
        ws.send_json({"action": "replay", "session_id": session_id, "speed": 50})
        ws.send_json({"action": "speed", "value": 0})
        assert collect(ws)[0] == live

        # Fork from an alternative of the third generated token.
        token = tree.branch_tokens("b0")[2]
        alternative = next(a for a in token["alternatives"] if not tree.nodes[a]["stops"])
        ws.send_json({"action": "fork", "session_id": session_id, "alternative": alternative})
        fork_events, done = collect(ws)
        assert done["session_id"] == session_id
        for event in fork_events:
            tree.apply(event)
        assert tree.nodes["b1"]["parent_id"] == token["parent_id"]
        tree.check()
        assert client.get(f"/api/traces/{session_id}").json() == live + fork_events

    listing = client.get("/api/traces").json()
    entry = next(t for t in listing if t["session_id"] == session_id)
    assert entry["question"] == QUESTION and entry["branches"] == 2


def test_info_and_static_files(cfg, probed):
    client = TestClient(create_app(cfg, probed))
    info = client.get("/api/info").json()
    assert (info["layer"], info["pooling"], info["threshold"], info["seed"]) == (2, "last", 0.5, cfg["seed"])
    page = client.get("/")
    assert page.status_code == 200 and "/static/app.js" in page.text
    for name in ("app.js", "tree.js", "style.css"):
        assert client.get(f"/static/{name}").status_code == 200
    assert client.get("/api/traces").json() == []
    assert client.get("/api/traces/nope").status_code == 404
    assert client.get("/api/traces/..%2Fconfig").status_code == 404


def test_server_reports_errors_and_keeps_the_connection(cfg, probed):
    client = TestClient(create_app(cfg, probed))
    with client.websocket_connect("/ws") as ws:
        for bad in (
            {"action": "dance"},
            {"action": "generate", "question": "   "},
            {"action": "replay", "session_id": "missing"},
            {"action": "replay", "session_id": "../../etc/passwd"},
            {"action": "fork", "session_id": "missing", "alternative": "b0.t1.a1"},
        ):
            ws.send_json(bad)
            message = ws.receive_json()
            assert message["kind"] == "error" and message["message"], bad
        ws.send_json({"action": "generate", "question": QUESTION, "seed": 1})
        events, _ = collect(ws)  # still usable after errors
        assert events[0]["type"] == "session_start"
        ws.send_json({"action": "fork", "session_id": events[0]["session_id"], "alternative": "b0.t999.a1"})
        assert "not an alternative" in ws.receive_json()["message"]


def approx_equal(a, b, path="tree"):
    """Deep equality with a tolerance for floats (JS and Python sum floats differently)."""
    if isinstance(a, float) or isinstance(b, float):
        assert isinstance(a, (int, float)) and isinstance(b, (int, float)), path
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12), f"{path}: {a} != {b}"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), f"{path}: keys {list(a)} != {list(b)}"
        for key in a:
            approx_equal(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            approx_equal(x, y, f"{path}[{i}]")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_browser_tree_matches_python_tree(cfg, probed):
    """static/tree.js and halluprobe/tree.py must rebuild the same tree from the same trace."""
    answer = None
    for seed in range(40):
        answer = probed.generate(QUESTION, seed=seed, trace=True, documents=["A short document."], **OPTIONS)
        if len(answer.token_ids) >= 4:
            break
    tree = ContextTree.from_events(read_trace(answer.trace_path))
    token = tree.branch_tokens("b0")[1]
    probed.fork(tree, next(a for a in token["alternatives"] if not tree.nodes[a]["stops"]))
    tree = ContextTree.from_events(read_trace(answer.trace_path))

    script = Path(__file__).resolve().parent / "js" / "build_tree.mjs"
    out = subprocess.run(["node", str(script), str(STATIC / "tree.js"), answer.trace_path], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    from_js = json.loads(out.stdout)

    expected = json.loads(json.dumps(tree.to_dict()))
    approx_equal(from_js["tree"], expected)
    assert from_js["lastSeq"] == tree.last_seq
    assert set(from_js["branches"]) == {"b0", "b1"}
    for branch_id, got in from_js["branches"].items():
        approx_equal(got["tokens"], json.loads(json.dumps(tree.context_tokens(branch_id))), f"{branch_id}.tokens")
        assert got["leaves"] == [leaf["id"] for leaf in tree.context_leaves(branch_id)]
        approx_equal(got["scores"], tree.scores(branch_id), f"{branch_id}.scores")
