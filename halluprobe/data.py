"""Datasets in one common format, split by question.

Every dataset is exposed through an adapter: a function that takes the `data` section of
the config and yields records

    {"prompt": <question>, "answer": <answer>, "label": 0 or 1, "documents": [<str>, ...]}

with label 1 = hallucinated. `documents` is optional supporting text. To add a dataset,
write one such function and decorate it with @register("name"); nothing else changes.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Callable, Iterable, Iterator

from .config import resolve_path, write_json

SPLITS = ("train", "val", "test")
ADAPTERS: dict[str, Callable[[dict], Iterable[dict]]] = {}


def register(name: str):
    def decorator(fn):
        ADAPTERS[name] = fn
        return fn

    return decorator


@register("halueval_qa")
def halueval_qa(data_cfg: dict) -> Iterator[dict]:
    """HaluEval QA: each question comes with one correct and one hallucinated answer."""
    try:
        from datasets import load_dataset

        rows = load_dataset(
            "pminervini/HaluEval", "qa", split="data", cache_dir=str(resolve_path(data_cfg["dir"]) / "hf_cache")
        )
    except Exception as err:  # no silent fallback: the real run must use the real data
        raise RuntimeError(
            "Could not download HaluEval QA (pminervini/HaluEval, config 'qa') from Hugging Face. "
            "Check the network connection, or point data.adapter at local_jsonl. "
            f"Original error: {err!r}"
        ) from err
    for row in rows:
        documents = [row["knowledge"]] if row.get("knowledge") else []
        yield {"prompt": row["question"], "answer": row["right_answer"], "label": 0, "documents": documents}
        yield {"prompt": row["question"], "answer": row["hallucinated_answer"], "label": 1, "documents": documents}


@register("local_jsonl")
def local_jsonl(data_cfg: dict) -> Iterator[dict]:
    """Our own data: a JSONL file with one {prompt, answer, label} object per line."""
    if not data_cfg.get("path"):
        raise ValueError("data.adapter is local_jsonl but data.path is not set")
    yield from read_jsonl(resolve_path(data_cfg["path"]))


def validate(record: dict) -> dict:
    for key in ("prompt", "answer", "label"):
        if key not in record:
            raise ValueError(f"Record is missing {key!r}: {record}")
    if record["label"] not in (0, 1):
        raise ValueError(f"label must be 0 or 1, got {record['label']!r}")
    if not str(record["answer"]).strip():
        raise ValueError(f"Record has an empty answer: {record}")
    return {
        "prompt": str(record["prompt"]),
        "answer": str(record["answer"]),
        "label": int(record["label"]),
        "documents": list(record.get("documents") or []),
    }


def question_key(prompt: str) -> str:
    """Records with the same (normalized) question share a key and therefore a split."""
    return hashlib.sha1(" ".join(prompt.lower().split()).encode("utf-8")).hexdigest()[:16]


def split_by_question(
    records: Iterable[dict],
    val_fraction: float,
    test_fraction: float,
    seed: int,
    max_questions: int | None = None,
) -> dict[str, list[dict]]:
    """Shuffle questions with a fixed seed and assign whole questions to train/val/test."""
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(question_key(record["prompt"]), []).append(record)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    if max_questions is not None:
        keys = keys[:max_questions]
    n = len(keys)
    n_val = int(round(n * val_fraction))
    n_test = int(round(n * test_fraction))
    if n - n_val - n_test < 1:
        raise ValueError(f"Only {n} questions: not enough for a train split")
    bounds = {"train": (0, n - n_val - n_test), "val": (n - n_val - n_test, n - n_test), "test": (n - n_test, n)}
    splits = {}
    for split, (lo, hi) in bounds.items():
        splits[split] = [dict(r, question_id=k, split=split) for k in keys[lo:hi] for r in groups[k]]
    return splits


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepared_dir(cfg: dict) -> Path:
    return resolve_path(cfg["data"]["dir"]) / "prepared"


def prepare(cfg: dict) -> dict:
    """Stage 1: load through the adapter, split by question, write JSONL per split."""
    data_cfg = cfg["data"]
    if data_cfg["adapter"] not in ADAPTERS:
        raise ValueError(f"Unknown data.adapter {data_cfg['adapter']!r}; available: {sorted(ADAPTERS)}")
    records = [validate(r) for r in ADAPTERS[data_cfg["adapter"]](data_cfg)]
    splits = split_by_question(
        records, data_cfg["val_fraction"], data_cfg["test_fraction"], cfg["seed"], data_cfg.get("max_questions")
    )
    stats = {"adapter": data_cfg["adapter"], "seed": cfg["seed"], "splits": {}}
    for split, rows in splits.items():
        write_jsonl(prepared_dir(cfg) / f"{split}.jsonl", rows)
        stats["splits"][split] = {
            "examples": len(rows),
            "questions": len({r["question_id"] for r in rows}),
            "hallucinated": sum(r["label"] for r in rows),
        }
    write_json(Path(cfg["runs_dir"]) / "data_stats.json", stats)
    return stats


def load_split(cfg: dict, split: str) -> list[dict]:
    path = prepared_dir(cfg) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/01_prepare_data.py first.")
    return read_jsonl(path)
