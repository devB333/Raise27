"""Glue shared by the training, sweep and evaluation scripts: cached activations in, probe out."""

from __future__ import annotations

import numpy as np

from .activations import load_activations, load_meta
from .config import resolve_path, read_json
from .modeling import resolve_device
from .probe import train_probe


def sweep_results_path(cfg: dict):
    return resolve_path(cfg["runs_dir"]) / "layer_sweep" / "results.json"


def resolve_probe_layer(cfg: dict, override: int | None = None) -> tuple[int, str]:
    """Which layer the probe attaches to, and why.

    An explicit layer wins. `auto` uses the best layer of the last layer sweep for the
    configured pooling, or the middle cached layer if no sweep has been run yet.
    """
    if override is not None:
        return int(override), "set with --layer"
    layer = cfg["probe"].get("layer", "auto")
    if layer != "auto":
        return int(layer), "set by probe.layer in the config"
    path = sweep_results_path(cfg)
    if path.exists():
        best = read_json(path)["best"][cfg["probe"]["pooling"]]
        return int(best["layer"]), f"best validation AUROC in the layer sweep ({best['val_auroc']:.3f})"
    layers = load_meta(cfg)["layers"]
    return layers[len(layers) // 2], "middle cached layer (no layer sweep found; run scripts/04_layer_sweep.py)"


def fit_probe(cfg, layer, pooling, probe_cfg=None, random_init=False, shuffle_seed=None):
    """Train a probe on cached train activations, early-stopping on cached val activations.

    shuffle_seed permutes the train and val labels with that seed (the "nothing to learn"
    control). One shuffle is a noisy control: when the classes are easy to separate, a probe
    fitted to noise still lands well above or below 0.5 by luck, so average several seeds.
    """
    probe_cfg = probe_cfg or cfg["probe"]
    x_train, y_train, _ = load_activations(cfg, "train", layer, pooling, random_init)
    x_val, y_val, _ = load_activations(cfg, "val", layer, pooling, random_init)
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        y_train, y_val = rng.permutation(y_train), rng.permutation(y_val)
    probe, info = train_probe(x_train, y_train, x_val, y_val, probe_cfg, cfg["seed"], resolve_device(cfg))
    info.update({"layer": layer, "pooling": pooling, "arch": probe_cfg["arch"], "n_train": len(y_train), "n_val": len(y_val)})
    return probe, info
