"""Stage 2: run prompt + answer through the frozen model and cache pooled hidden states.

Cache layout (float16, sharded, resumable):

    <cache_dir>/<model tag>/meta.json
    <cache_dir>/<model tag>/<split>/shard-00000.npz
        last    [n, n_layers, hidden]  hidden state at the last answer token
        mean    [n, n_layers, hidden]  mean hidden state over the answer tokens only
        labels  [n]                    1 = hallucinated
        answer_tokens [n]              number of answer tokens

A shard is written to a temporary file and renamed, so an interrupted run leaves only
complete shards behind and the next run continues after them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from .config import read_json, resolve_path, set_seed, write_json
from .data import SPLITS, load_split
from .modeling import HiddenStateTap, default_batch_size, load_model, load_tokenizer, resolve_layers
from .prompting import encode_example

POOLINGS = ("last", "mean")
_F16_MAX = float(np.finfo(np.float16).max)


def cache_root(cfg: dict, random_init: bool = False) -> Path:
    tag = re.sub(r"[^A-Za-z0-9._-]+", "__", cfg["model"]["name"]) + ("--randinit" if random_init else "")
    return resolve_path(cfg["extraction"]["cache_dir"]) / tag


def pad_batch(sequences: list[list[int]], answer_starts: list[int], pad_id: int, device):
    """Right-pad to a batch. Returns input_ids, attention_mask and the answer-token mask."""
    width = max(len(s) for s in sequences)
    input_ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(sequences), width), dtype=torch.long)
    answer_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    for i, (seq, start) in enumerate(zip(sequences, answer_starts)):
        input_ids[i, : len(seq)] = torch.tensor(seq)
        attention[i, : len(seq)] = 1
        answer_mask[i, start : len(seq)] = True  # answer tokens only: not the prompt, not the padding
    return input_ids.to(device), attention.to(device), answer_mask.to(device)


def pool_hidden(hidden: torch.Tensor, answer_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pool [batch, seq, hidden] over the answer tokens. Returns {"last": [B, H], "mean": [B, H]}."""
    hidden = hidden.float()
    mask = answer_mask.to(hidden.device)
    positions = torch.arange(mask.shape[1], device=hidden.device).expand_as(mask)
    last_index = torch.where(mask, positions, torch.full_like(positions, -1)).max(dim=1).values
    if (last_index < 0).any():
        raise ValueError("Every example needs at least one answer token")
    last = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_index]
    weights = mask.unsqueeze(-1).float()
    mean = (hidden * weights).sum(dim=1) / weights.sum(dim=1)
    return {"last": last, "mean": mean}


@torch.no_grad()
def extract_batch(model, tap: HiddenStateTap, input_ids, attention_mask, answer_mask) -> dict[str, torch.Tensor]:
    """One forward pass. Returns {"last": [B, L, H], "mean": [B, L, H]} for the tapped layers.

    Only the transformer blocks run (`model.base_model`), not the vocabulary projection: the
    hooks have all fired by then, and its [batch, seq, vocab] logits would be by far the
    largest tensor of the pass (over 1 GB per batch for Qwen's 152k-token vocabulary).
    """
    model.base_model(input_ids=input_ids, attention_mask=attention_mask)
    pooled = [pool_hidden(tap.hidden[layer], answer_mask) for layer in tap.layers]
    return {name: torch.stack([p[name] for p in pooled], dim=1) for name in POOLINGS}


def _to_f16(x: torch.Tensor) -> np.ndarray:
    arr = x.cpu().numpy()
    if not np.isfinite(arr).all():
        raise FloatingPointError("Non-finite activations: try model.dtype float32")
    return np.clip(arr, -_F16_MAX, _F16_MAX).astype(np.float16)


def _fingerprint(records: list[dict]) -> str:
    digest = hashlib.sha1()
    for r in records:
        digest.update(json.dumps([r["prompt"], r["answer"], r["label"], r.get("documents")]).encode("utf-8"))
    return digest.hexdigest()


def extract_split(cfg, model, tokenizer, records, split: str, random_init=False, overwrite=False, log=print) -> dict:
    """Extract and cache one split. Safe to re-run: finished shards are skipped."""
    ex_cfg = cfg["extraction"]
    root = cache_root(cfg, random_init)
    layers = resolve_layers(ex_cfg.get("layers", "all"), model)
    use_documents = cfg["data"].get("use_documents", False)
    meta = {
        "model": cfg["model"]["name"],
        "random_init": random_init,
        "seed": cfg["seed"],
        "layers": layers,
        "hidden_size": model.config.hidden_size,
        "num_hidden_layers": model.config.num_hidden_layers,
        "prompt": cfg["prompt"],
        "use_documents": use_documents,
        "max_tokens": ex_cfg["max_tokens"],
        "shard_size": ex_cfg["shard_size"],
        "dtype": "float16",
    }
    split_meta = {"examples": len(records), "fingerprint": _fingerprint(records)}

    meta_path = root / "meta.json"
    split_dir = root / split
    if meta_path.exists() and not overwrite:
        old = read_json(meta_path)
        old_splits = old.pop("splits", {})
        if old != meta or old_splits.get(split, split_meta) != split_meta:
            raise RuntimeError(
                f"{root} holds activations made with different settings or data. "
                "Re-run with --overwrite to replace them."
            )
        meta["splits"] = old_splits
    else:
        meta["splits"] = {}
    if overwrite and split_dir.exists():
        for old_shard in split_dir.glob("shard-*.npz*"):
            old_shard.unlink()
    meta["splits"][split] = split_meta
    split_dir.mkdir(parents=True, exist_ok=True)
    write_json(meta_path, meta)

    device = next(model.parameters()).device
    batch_size = default_batch_size(cfg, device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    shard_size = ex_cfg["shard_size"]
    n_shards = (len(records) + shard_size - 1) // shard_size
    done = skipped = 0
    with HiddenStateTap(model, layers) as tap:
        for shard in range(n_shards):
            path = split_dir / f"shard-{shard:05d}.npz"
            if path.exists():
                skipped += 1
                continue
            rows = records[shard * shard_size : (shard + 1) * shard_size]
            parts = {name: [] for name in POOLINGS}
            answer_tokens = []
            for i in range(0, len(rows), batch_size):
                encoded = [
                    encode_example(
                        tokenizer,
                        cfg["prompt"],
                        r["prompt"],
                        r["answer"],
                        r.get("documents", []) if use_documents else (),
                        ex_cfg["max_tokens"],
                    )
                    for r in rows[i : i + batch_size]
                ]
                ids, starts = [e[0] for e in encoded], [e[1] for e in encoded]
                pooled = extract_batch(model, tap, *pad_batch(ids, starts, pad_id, device))
                for name in POOLINGS:
                    parts[name].append(_to_f16(pooled[name]))
                answer_tokens += [len(seq) - start for seq, start in zip(ids, starts)]
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as f:
                np.savez(
                    f,
                    last=np.concatenate(parts["last"]),
                    mean=np.concatenate(parts["mean"]),
                    labels=np.array([r["label"] for r in rows], dtype=np.int8),
                    answer_tokens=np.array(answer_tokens, dtype=np.int32),
                )
            os.replace(tmp, path)
            done += 1
            log(f"  [{split}] shard {shard + 1}/{n_shards} written ({len(rows)} examples)")
    return {"split": split, "examples": len(records), "shards": n_shards, "written": done, "skipped": skipped}


def extract_all(cfg: dict, random_init: bool = False, overwrite: bool = False, log=print) -> dict:
    """Stage 2 entry point: load the frozen model and cache every split."""
    set_seed(cfg["seed"])
    tokenizer = load_tokenizer(cfg)
    model = load_model(cfg, random_init=random_init)
    device, dtype = next(model.parameters()).device, next(model.parameters()).dtype
    log(
        f"Model {cfg['model']['name']}{' (random init)' if random_init else ''}: "
        f"{model.config.num_hidden_layers} blocks, hidden size {model.config.hidden_size}, on {device} as {dtype}"
    )
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    results = [
        extract_split(cfg, model, tokenizer, load_split(cfg, split), split, random_init, overwrite, log)
        for split in SPLITS
    ]
    summary = {
        "model": cfg["model"]["name"],
        "random_init": random_init,
        "device": str(device),
        "dtype": str(dtype),
        "cache": str(cache_root(cfg, random_init)),
        "seconds": round(time.time() - started, 1),
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
        "splits": results,
    }
    write_json(f"{cfg['runs_dir']}/extraction{'_randinit' if random_init else ''}.json", summary)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def cache_is_complete(cfg: dict, random_init: bool = False) -> bool:
    """True when every split has all of its shards on disk."""
    path = cache_root(cfg, random_init) / "meta.json"
    if not path.exists():
        return False
    meta = read_json(path)
    for split in SPLITS:
        examples = meta["splits"].get(split, {}).get("examples")
        if examples is None:
            return False
        n_shards = (examples + meta["shard_size"] - 1) // meta["shard_size"]
        if len(list((path.parent / split).glob("shard-*.npz"))) != n_shards:
            return False
    return True


def load_meta(cfg: dict, random_init: bool = False) -> dict:
    path = cache_root(cfg, random_init) / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"No cached activations at {path.parent}. Run scripts/02_extract_activations.py first.")
    return read_json(path)


def load_activations(cfg: dict, split: str, layer: int, pooling: str, random_init: bool = False):
    """Load one layer of one split from the cache: (X float32 [N, H], y int64 [N], answer_tokens [N])."""
    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
    meta = load_meta(cfg, random_init)
    if layer not in meta["layers"]:
        raise ValueError(f"Layer {layer} is not in the cache (cached layers: {meta['layers']})")
    column = meta["layers"].index(layer)
    split_dir = cache_root(cfg, random_init) / split
    expected = meta["splits"].get(split, {}).get("examples")
    xs, ys, lengths = [], [], []
    for path in sorted(split_dir.glob("shard-*.npz")):
        with np.load(path) as shard:
            xs.append(shard[pooling][:, column].astype(np.float32))
            ys.append(shard["labels"].astype(np.int64))
            lengths.append(shard["answer_tokens"])
    if not xs or sum(len(y) for y in ys) != expected:
        raise RuntimeError(
            f"Cache for split {split!r} is incomplete ({sum(len(y) for y in ys)} of {expected} examples). "
            "Re-run scripts/02_extract_activations.py to finish it."
        )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(lengths)
