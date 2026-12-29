"""Stage 2: cache pooled hidden states of the frozen model for every split.

Re-running continues an interrupted extraction. Use --random-init to cache activations
from a randomly initialized copy of the model (the control used by stage 5).
"""

import _bootstrap  # noqa: F401

from halluprobe.activations import extract_all
from halluprobe.config import base_parser, load_config


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--random-init", action="store_true", help="use a randomly initialized copy of the model")
    parser.add_argument("--overwrite", action="store_true", help="discard an existing cache made with other settings")
    args = parser.parse_args()
    summary = extract_all(load_config(args.config), args.random_init, args.overwrite)
    for s in summary["splits"]:
        print(f"  {s['split']:5s} {s['examples']} examples, {s['written']} shards written, {s['skipped']} already cached")
    print(f"Cached to {summary['cache']} in {summary['seconds']}s")


if __name__ == "__main__":
    main()
