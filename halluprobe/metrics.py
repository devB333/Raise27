"""Binary classification metrics in plain NumPy. Label 1 = hallucinated; scores are P(label = 1)."""

from __future__ import annotations

import numpy as np


def _prep(y, s):
    return np.asarray(y).astype(bool), np.asarray(s, dtype=np.float64)


def auroc(y, s) -> float:
    """Area under the ROC curve via the rank-sum statistic (ties get average ranks)."""
    y, s = _prep(y, s)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    average_rank = (ends - counts + ends + 1) / 2.0  # 1-based
    ranks = average_rank[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc(y, s) -> float:
    """Average precision: sum over distinct thresholds of (recall step) x precision."""
    y, s = _prep(y, s)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted, s_sorted = y[order], s[order]
    last_of_tie = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s) - 1]
    tp = np.cumsum(y_sorted)[last_of_tie]
    predicted = last_of_tie + 1
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * (tp / predicted)))


def confusion_metrics(y, s, threshold: float) -> dict:
    y, s = _prep(y, s)
    pred = s >= threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": (tp + tn) / max(1, len(y)),
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "precision": precision,
        "recall": recall,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
    }


def choose_threshold(y, s, metric: str = "youden") -> float:
    """Threshold on validation scores that maximizes youden (TPR - FPR), f1 or accuracy.

    Candidates are midpoints between neighbouring distinct scores; ties go to the candidate
    closest to 0.5.
    """
    y, s = _prep(y, s)
    distinct = np.unique(s)
    candidates = np.r_[distinct[0], (distinct[:-1] + distinct[1:]) / 2.0] if len(distinct) > 1 else distinct

    def value(t):
        m = confusion_metrics(y, s, t)
        return m["recall"] + m["specificity"] - 1.0 if metric == "youden" else m[metric]

    if metric not in ("youden", "f1", "accuracy"):
        raise ValueError(f"Unknown threshold metric {metric!r}")
    best = max(candidates, key=lambda t: (round(value(t), 12), -abs(t - 0.5)))
    return float(best)


def ece(y, s, n_bins: int = 10) -> float:
    """Expected calibration error of P(label = 1) over equal-width probability bins."""
    y, s = _prep(y, s)
    bins = np.minimum((s * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            total += in_bin.mean() * abs(s[in_bin].mean() - y[in_bin].mean())
    return float(total)


def evaluate(y, s, threshold: float, n_bins: int = 10) -> dict:
    out = {"auroc": auroc(y, s), "auprc": auprc(y, s), "threshold": float(threshold)}
    out.update(confusion_metrics(y, s, threshold))
    out["ece"] = ece(y, s, n_bins)
    out["n"] = int(len(np.asarray(y)))
    return out
