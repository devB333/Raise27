"""Stage 4: linear probe on every cached layer -> table and plot of validation AUROC by layer."""

import _bootstrap  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from halluprobe.activations import POOLINGS, load_meta
from halluprobe.config import base_parser, load_config, resolve_path, set_seed, write_json
from halluprobe.experiments import fit_probe, sweep_results_path

LABELS = {"last": "last answer token", "mean": "mean over answer tokens"}
COLORS = {"last": "#257de0", "mean": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def markdown_table(rows, best) -> str:
    lines = ["| layer | val AUROC (last token) | val AUROC (mean pooled) |", "|---:|---:|---:|"]
    for row in rows:
        cells = [
            f"**{row[p]['val_auroc']:.4f}**" if best[p]["layer"] == row["layer"] else f"{row[p]['val_auroc']:.4f}"
            for p in POOLINGS
        ]
        lines.append(f"| {row['layer']} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def plot(rows, best, model_name, n_train, n_val, path):
    layers = [r["layer"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    for pooling in POOLINGS:
        values = [r[pooling]["val_auroc"] for r in rows]
        ax.plot(layers, values, color=COLORS[pooling], linewidth=2, marker="o", markersize=4.5, label=LABELS[pooling])
        top = best[pooling]
        ax.plot([top["layer"]], [top["val_auroc"]], "o", markersize=9, markerfacecolor=COLORS[pooling], markeredgecolor="white", markeredgewidth=2)
        ax.annotate(
            f"best: layer {top['layer']} ({top['val_auroc']:.3f})",
            (top["layer"], top["val_auroc"]),
            textcoords="offset points",
            xytext=(0, 10 if pooling == "last" else -17),
            ha="center",
            fontsize=9,
            color=INK,
        )
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(layers[0], 0.5, " chance", color=MUTED, fontsize=9, ha="left", va="bottom")
    lowest = min(r[p]["val_auroc"] for r in rows for p in POOLINGS)
    ax.set_ylim(min(0.45, lowest - 0.03), 1.07)  # headroom so the "best" labels clear the title
    ax.set_xticks(layers if len(layers) <= 30 else layers[::2])
    ax.set_xlabel("Layer (0 = embeddings, k = output of block k)", color=MUTED)
    ax.set_ylabel("Validation AUROC", color=MUTED)
    ax.set_title(
        f"Linear probe validation AUROC by layer\n{model_name}, {n_train} train / {n_val} val examples",
        loc="left",
        fontsize=11,
        color=INK,
        pad=14,
    )
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.12), labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    meta = load_meta(cfg)
    linear_cfg = dict(cfg["probe"], arch="linear")

    rows = []
    for layer in meta["layers"]:
        row = {"layer": layer}
        for pooling in POOLINGS:
            _, info = fit_probe(cfg, layer, pooling, linear_cfg)
            row[pooling] = {k: info[k] for k in ("val_auroc", "train_auroc", "best_epoch")}
            n_train, n_val = info["n_train"], info["n_val"]
        rows.append(row)
        print(f"  layer {layer:2d}  last {row['last']['val_auroc']:.4f}  mean {row['mean']['val_auroc']:.4f}")

    best = {}
    for pooling in POOLINGS:
        top = max(rows, key=lambda r: r[pooling]["val_auroc"])
        best[pooling] = {"layer": top["layer"], "val_auroc": top[pooling]["val_auroc"]}

    out_dir = sweep_results_path(cfg).parent
    table = markdown_table(rows, best)
    write_json(sweep_results_path(cfg), {"model": meta["model"], "n_train": n_train, "n_val": n_val, "best": best, "layers": rows})
    (out_dir / "table.md").write_text(table + "\n", encoding="utf-8")
    plot(rows, best, meta["model"], n_train, n_val, out_dir / "auroc_by_layer.png")

    print("\n" + table + "\n")
    for pooling in POOLINGS:
        print(f"Best layer for '{pooling}' pooling: {best[pooling]['layer']} (val AUROC {best[pooling]['val_auroc']:.4f})")
    print(f"Wrote {resolve_path(out_dir)}/results.json, table.md and auroc_by_layer.png")


if __name__ == "__main__":
    main()
