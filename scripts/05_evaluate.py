"""Stage 5: held-out test metrics for the trained probe, next to control baselines.

Baselines (same layer, pooling and architecture as the probe):
  shuffled labels   - probes trained on permuted labels, averaged over several shuffles
                      (evaluation.shuffle_repeats); the average should sit at chance.
  random-init model - probe trained on activations of a randomly initialized copy of the
                      model; shows how much is learnable from surface features of the text
                      without any pretrained knowledge.
  answer length     - no probe at all: the number of answer tokens used as the score.
"""

import _bootstrap  # noqa: F401

import numpy as np

from halluprobe.activations import cache_is_complete, extract_all, load_activations
from halluprobe.config import base_parser, load_config, set_seed, write_json
from halluprobe.experiments import fit_probe
from halluprobe.metrics import auroc, evaluate
from halluprobe.modeling import resolve_device
from halluprobe.probe import load_checkpoint

COLUMNS = ("auroc", "auprc", "accuracy", "f1", "ece", "threshold")


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--checkpoint", help="override probe.checkpoint")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    bins = cfg["evaluation"]["ece_bins"]

    probe, meta = load_checkpoint(args.checkpoint or cfg["probe"]["checkpoint"], resolve_device(cfg))
    layer, pooling = meta["layer"], meta["pooling"]
    probe_cfg = dict(cfg["probe"], arch=probe.arch, hidden_sizes=probe.hidden_sizes, dropout=probe.dropout)
    x_test, y_test, answer_tokens = load_activations(cfg, "test", layer, pooling)
    results = {"probe": evaluate(y_test, probe.predict_proba(x_test), meta["threshold"], bins)}

    shuffles = []
    for repeat in range(cfg["evaluation"].get("shuffle_repeats", 5)):
        shuffled, info = fit_probe(cfg, layer, pooling, probe_cfg, shuffle_seed=cfg["seed"] + repeat)
        shuffles.append(evaluate(y_test, shuffled.predict_proba(x_test), info["threshold"], bins))
    results["shuffled_labels"] = {c: float(np.mean([s[c] for s in shuffles])) for c in COLUMNS}
    shuffled_aurocs = [s["auroc"] for s in shuffles]

    if not cache_is_complete(cfg, random_init=True):
        print("Caching activations of a randomly initialized model for the baseline...")
        extract_all(cfg, random_init=True)
    random_probe, info = fit_probe(cfg, layer, pooling, probe_cfg, random_init=True)
    x_random, y_random, _ = load_activations(cfg, "test", layer, pooling, random_init=True)
    results["random_init_model"] = evaluate(y_random, random_probe.predict_proba(x_random), info["threshold"], bins)

    length_auroc = auroc(y_test, answer_tokens)
    report = {
        "checkpoint": {k: meta[k] for k in ("model_name", "layer", "pooling", "threshold", "val_auroc")},
        "arch": probe.arch,
        "test": results,
        "shuffled_labels_aurocs": shuffled_aurocs,
        "answer_length_auroc": length_auroc,
    }
    path = write_json(f"{cfg['runs_dir']}/eval.json", report)

    print(f"Test set: {results['probe']['n']} examples. Probe: {probe.arch}, layer {layer}, pooling '{pooling}'.\n")
    print(f"| {'':18s} | " + " | ".join(f"{c:>9s}" for c in COLUMNS) + " |")
    print(f"|{'-' * 20}|" + "|".join("-" * 10 + ":" for _ in COLUMNS) + "|")
    for name, m in results.items():
        print(f"| {name:18s} | " + " | ".join(f"{m[c]:9.4f}" for c in COLUMNS) + " |")
    print(
        f"\nshuffled_labels is the mean of {len(shuffles)} shuffles; "
        f"their AUROCs ranged from {min(shuffled_aurocs):.4f} to {max(shuffled_aurocs):.4f}."
    )
    print(f"Answer length alone (token count as the score): AUROC {length_auroc:.4f}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
