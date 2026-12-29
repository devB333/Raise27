"""Stage 3: the probe itself, its training loop and its checkpoint format.

The probe only ever sees cached activations during training. Input standardization
(train-set mean and std) lives inside the module as buffers, so it is saved with the
weights and applied identically at inference time.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import resolve_path
from .metrics import auroc, choose_threshold

CHECKPOINT_VERSION = 1


class Probe(nn.Module):
    """Linear (logistic regression) or small MLP probe. Outputs one logit per input vector."""

    def __init__(self, input_dim: int, arch: str = "linear", hidden_sizes=(), dropout: float = 0.0):
        super().__init__()
        if arch not in ("linear", "mlp"):
            raise ValueError(f"arch must be 'linear' or 'mlp', got {arch!r}")
        hidden_sizes = [int(h) for h in hidden_sizes] if arch == "mlp" else []
        if arch == "mlp" and not 1 <= len(hidden_sizes) <= 2:
            raise ValueError("An mlp probe needs one or two hidden layers")
        self.input_dim, self.arch, self.hidden_sizes, self.dropout = int(input_dim), arch, hidden_sizes, float(dropout)
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("std", torch.ones(input_dim))
        layers, width = [], input_dim
        for hidden in hidden_sizes:
            layers += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def set_standardization(self, x: torch.Tensor) -> None:
        """Store mean/std of the training activations."""
        self.mean.copy_(x.mean(dim=0))
        self.std.copy_(x.std(dim=0).clamp_min(1e-6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x) -> np.ndarray:
        """P(hallucinated) for a [N, input_dim] array or tensor."""
        self.eval()
        x = torch.as_tensor(x, dtype=torch.float32, device=self.mean.device)
        return torch.sigmoid(self(x)).cpu().numpy()


def train_probe(x_train, y_train, x_val, y_val, probe_cfg: dict, seed: int, device="cpu") -> tuple[Probe, dict]:
    """Train with AdamW + BCE, early-stopping on validation AUROC. Returns (best probe, history)."""
    torch.manual_seed(seed)
    x_train = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    probe = Probe(
        x_train.shape[1], probe_cfg["arch"], probe_cfg.get("hidden_sizes", ()), probe_cfg.get("dropout", 0.0)
    ).to(device)
    probe.set_standardization(x_train)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=probe_cfg["lr"], weight_decay=probe_cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    shuffler = torch.Generator().manual_seed(seed)
    batch_size = probe_cfg["batch_size"]

    best_auroc, best_epoch, best_state, history = -1.0, 0, copy.deepcopy(probe.state_dict()), []
    for epoch in range(1, probe_cfg["max_epochs"] + 1):
        probe.train()
        order = torch.randperm(len(x_train), generator=shuffler).to(device)
        total = 0.0
        for i in range(0, len(order), batch_size):
            batch = order[i : i + batch_size]
            loss = loss_fn(probe(x_train[batch]), y_train_t[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        val_auroc = auroc(y_val, probe.predict_proba(x_val))
        history.append({"epoch": epoch, "train_loss": total / len(order), "val_auroc": val_auroc})
        if val_auroc > best_auroc + 1e-6:
            best_auroc, best_epoch, best_state = val_auroc, epoch, copy.deepcopy(probe.state_dict())
        elif epoch - best_epoch >= probe_cfg["patience"]:
            break
    probe.load_state_dict(best_state)
    probe.eval()
    val_scores = probe.predict_proba(x_val)
    info = {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_auroc": best_auroc,
        "train_auroc": auroc(y_train, probe.predict_proba(x_train)),
        "threshold": choose_threshold(y_val, val_scores, probe_cfg.get("threshold_metric", "youden")),
        "history": history,
    }
    return probe, info


def save_checkpoint(path, probe: Probe, meta: dict) -> Path:
    """Save weights, standardization statistics and everything needed to attach the probe.

    `meta` should carry at least: layer, pooling, threshold, model_name, num_hidden_layers.
    """
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CHECKPOINT_VERSION,
        "arch": probe.arch,
        "input_dim": probe.input_dim,
        "hidden_sizes": probe.hidden_sizes,
        "dropout": probe.dropout,
        "state_dict": {k: v.detach().cpu() for k, v in probe.state_dict().items()},  # includes mean/std
        "meta": meta,
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path, device="cpu") -> tuple[Probe, dict]:
    path = resolve_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Probe checkpoint {path} not found. Run scripts/03_train_probe.py first.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported probe checkpoint version {payload.get('version')!r} in {path}")
    probe = Probe(payload["input_dim"], payload["arch"], payload["hidden_sizes"], payload["dropout"])
    probe.load_state_dict(payload["state_dict"])
    return probe.to(device).eval(), payload["meta"]
