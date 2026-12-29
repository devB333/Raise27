"""Stage 1: download the dataset, convert to {prompt, answer, label}, split by question."""

import _bootstrap  # noqa: F401

from halluprobe.config import base_parser, load_config, set_seed
from halluprobe.data import prepare, prepared_dir


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    stats = prepare(cfg)
    print(f"Prepared data with adapter '{stats['adapter']}' -> {prepared_dir(cfg)}")
    for split, s in stats["splits"].items():
        print(f"  {split:5s} {s['examples']:6d} examples  {s['questions']:6d} questions  {s['hallucinated']:6d} hallucinated")


if __name__ == "__main__":
    main()
