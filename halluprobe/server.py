"""Backend for the live context tree: runs traced generation and streams the events.

    GET  /                    the single-page GUI (halluprobe/static, no build step)
    GET  /api/info            model, probe layer, threshold and generation defaults
    GET  /api/traces          saved sessions under runs/traces/
    GET  /api/traces/{id}     every event of one saved session
    WS   /ws                  client sends an action, server streams events back

WebSocket actions (JSON):
    {"action": "generate", "question": ..., "documents": [...], "instructions": ..., "seed": ..., ...}
    {"action": "fork", "session_id": ..., "alternative": "<alternative node id>"}
    {"action": "replay", "session_id": ..., "speed": 1.0}     speed 0 = as fast as possible
    {"action": "speed", "value": 4.0}                          changes a running replay
    {"action": "stop"}                                         stops a running replay

Server messages:
    {"kind": "event", "source": "live" | "replay", "event": {...}}   one trace event, unchanged
    {"kind": "done", "source": ..., "session_id": ...}
    {"kind": "error", "message": ...}

A replay sends exactly the saved events through the same channel, so the GUI cannot tell
it from a live session.
"""

from __future__ import annotations

import asyncio
import re
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import resolve_path
from .tracing import read_trace, trace_path
from .tree import ContextTree

STATIC = Path(__file__).resolve().parent / "static"
MAX_REPLAY_GAP = 1.0  # seconds: never wait longer than this between two replayed events
GENERATION_KEYS = ("max_new_tokens", "do_sample", "temperature", "top_p")


class NoCacheStatic(StaticFiles):
    """Static files that the browser must revalidate, so an edited GUI file shows up on reload."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def _check_id(session_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id or ""):
        raise ValueError(f"Bad session id {session_id!r}")
    return session_id


def create_app(cfg: dict, probed=None) -> FastAPI:
    """`probed` may be injected (tests); otherwise the model and probe load on first use."""
    app = FastAPI(title="halluprobe context tree")
    trace_dir = resolve_path(cfg["tracing"]["dir"])
    model_lock = threading.Lock()  # one generation at a time: there is one model
    holder = {"probed": probed}

    def get_probed():
        if holder["probed"] is None:
            from .wrapper import ProbedModel

            holder["probed"] = ProbedModel.from_config(cfg)
        return holder["probed"]

    def load_events(session_id: str) -> list[dict]:
        path = trace_path(trace_dir, _check_id(session_id))
        if not path.exists():
            raise FileNotFoundError(f"No saved trace {session_id!r}")
        return read_trace(path)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", NoCacheStatic(directory=STATIC), name="static")

    @app.get("/api/info")
    def info():
        p = get_probed()
        return {
            "model": p.meta.get("model_name"),
            "layer": p.layer,
            "pooling": p.pooling,
            "threshold": p.threshold,
            "arch": p.probe.arch,
            "generation": p.generation,
            "top_k_alternatives": p.tracing["top_k_alternatives"],
            "seed": cfg["seed"],
        }

    @app.get("/api/traces")
    def traces():
        out = []
        for path in sorted(trace_dir.glob("*.jsonl"), reverse=True):
            try:
                tree = ContextTree.from_events(read_trace(path))
            except Exception:  # a damaged trace should not hide the others
                continue
            result = tree.result or {}
            out.append(
                {
                    "session_id": path.stem,
                    "created_at": tree.session["created_at"],
                    "question": tree.session["input"]["question"],
                    "text": result.get("text"),
                    "score": result.get("score"),
                    "branches": len(tree.branches()),
                }
            )
        return out

    @app.get("/api/traces/{session_id}")
    def trace(session_id: str):
        try:
            return load_events(session_id)
        except (FileNotFoundError, ValueError) as err:
            raise HTTPException(404, str(err))

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        loop = asyncio.get_running_loop()
        replay = {"speed": 1.0, "task": None}
        busy = {"task": None}

        async def run_model(work, session_hint=None):
            """Run `work(on_event)` in a thread, forwarding its events as they are emitted."""
            queue: asyncio.Queue = asyncio.Queue()
            seen = {"session_id": session_hint}

            def on_event(event):
                seen["session_id"] = event["session_id"]
                loop.call_soon_threadsafe(queue.put_nowait, {"kind": "event", "source": "live", "event": event})

            def target():
                try:
                    with model_lock:
                        work(on_event)
                except Exception as err:
                    loop.call_soon_threadsafe(queue.put_nowait, {"kind": "error", "message": f"{type(err).__name__}: {err}"})
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            future = loop.run_in_executor(None, target)
            while (message := await queue.get()) is not None:
                await websocket.send_json(message)
            await future
            await websocket.send_json({"kind": "done", "source": "live", "session_id": seen["session_id"]})

        async def run_replay(session_id: str):
            events = load_events(session_id)
            previous = None
            for event in events:
                if previous is not None and replay["speed"] > 0:
                    await asyncio.sleep(min(max(event["t"] - previous, 0.0), MAX_REPLAY_GAP) / replay["speed"])
                previous = event["t"]
                await websocket.send_json({"kind": "event", "source": "replay", "event": event})
            await websocket.send_json({"kind": "done", "source": "replay", "session_id": session_id})

        def running(task):
            return task is not None and not task.done()

        def start_generate(message):
            p = get_probed()
            overrides = {k: message[k] for k in GENERATION_KEYS if message.get(k) is not None}
            return lambda on_event: p.generate(
                message["question"],
                documents=[d for d in message.get("documents") or [] if d.strip()],
                instructions=message.get("instructions") or None,
                seed=int(message.get("seed") or cfg["seed"]),
                trace=True,
                on_event=on_event,
                **overrides,
            )

        def start_fork(message):
            p = get_probed()
            session_id = _check_id(message["session_id"])
            tree = ContextTree.from_events(load_events(session_id))
            return lambda on_event: p.fork(tree, message["alternative"], on_event=on_event)

        try:
            while True:
                message = await websocket.receive_json()
                action = message.get("action")
                try:
                    if action in ("generate", "fork"):
                        if running(busy["task"]):
                            raise RuntimeError("A generation is already running")
                        if running(replay["task"]):
                            replay["task"].cancel()
                        if action == "generate" and not (message.get("question") or "").strip():
                            raise ValueError("The question is empty")
                        work = start_generate(message) if action == "generate" else start_fork(message)
                        busy["task"] = asyncio.create_task(run_model(work, message.get("session_id")))
                    elif action == "replay":
                        if running(busy["task"]):
                            raise RuntimeError("A generation is already running")
                        if running(replay["task"]):
                            replay["task"].cancel()
                        load_events(message["session_id"])  # fail early if it does not exist
                        replay["speed"] = float(message.get("speed", 1.0))
                        replay["task"] = asyncio.create_task(run_replay(message["session_id"]))
                    elif action == "speed":
                        replay["speed"] = float(message["value"])
                    elif action == "stop":
                        if running(replay["task"]):
                            replay["task"].cancel()
                    else:
                        raise ValueError(f"Unknown action {action!r}")
                except Exception as err:
                    await websocket.send_json({"kind": "error", "message": f"{type(err).__name__}: {err}"})
        except WebSocketDisconnect:
            pass
        finally:
            for task in (replay["task"], busy["task"]):
                if running(task):
                    task.cancel()

    return app
