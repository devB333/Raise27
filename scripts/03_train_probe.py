"""Stage 3: train the probe on cached activations and save a self-contained checkpoint."""

import _bootstrap  # noqa: F401

from halluprobe.activations import POOLINGS, load_meta
from halluprobe.config import base_parser, load_config, set_seed, write_json
from halluprobe.experiments import fit_probe, resolve_probe_layer
from halluprobe.probe import save_checkpoint


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--arch", choices=["linear", "mlp"], help="override probe.arch")
    parser.add_argument("--layer", type=int, help="override probe.layer")
    parser.add_argument("--pooling", choices=POOLINGS, help="override probe.pooling")
    parser.add_argument("--checkpoint", help="override probe.checkpoint")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    probe_cfg = dict(cfg["probe"])
    for key in ("arch", "pooling", "checkpoint"):
        if getattr(args, key):
            probe_cfg[key] = getattr(args, key)
    cfg["probe"] = probe_cfg
    layer, why = resolve_probe_layer(cfg, args.layer)
    print(f"Training a {probe_cfg['arch']} probe on layer {layer} ({why}), pooling '{probe_cfg['pooling']}'")

    probe, info = fit_probe(cfg, layer, probe_cfg["pooling"], probe_cfg)
    cache_meta = load_meta(cfg)
    meta = {
        "model_name": cache_meta["model"],
        "num_hidden_layers": cache_meta["num_hidden_layers"],
        "hidden_size": cache_meta["hidden_size"],
        "layer": layer,
        "pooling": probe_cfg["pooling"],
        "threshold": info["threshold"],
        "threshold_metric": probe_cfg["threshold_metric"],
        "val_auroc": info["val_auroc"],
        "prompt": cache_meta["prompt"],
        "use_documents": cache_meta["use_documents"],
        "seed": cfg["seed"],
    }
    path = save_checkpoint(probe_cfg["checkpoint"], probe, meta)
    write_json(f"{cfg['runs_dir']}/probe_train.json", {"checkpoint": str(path), "layer_choice": why, **info})
    print(
        f"  best epoch {info['best_epoch']} of {info['epochs_run']}: val AUROC {info['val_auroc']:.4f}, "
        f"train AUROC {info['train_auroc']:.4f}, threshold {info['threshold']:.3f}"
    )
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
