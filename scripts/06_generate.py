"""Stage 6: generate an answer with the probe attached and print its hallucination score."""

import _bootstrap  # noqa: F401

from halluprobe.config import base_parser, load_config, set_seed
from halluprobe.wrapper import ProbedModel


def main():
    parser = base_parser(__doc__)
    parser.add_argument("question", nargs="+", help="one or more questions")
    parser.add_argument("--checkpoint", help="override probe.checkpoint")
    parser.add_argument("--per-token", action="store_true", help="also print the probe score at each answer token")
    parser.add_argument("--seed", type=int, help="sampling seed (defaults to the config seed)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    probed = ProbedModel.from_config(cfg, args.checkpoint)
    print(f"Probe at layer {probed.layer}, pooling '{probed.pooling}', threshold {probed.threshold:.3f}\n")
    for question in args.question:
        result = probed.generate(question, per_token=args.per_token, seed=cfg["seed"] if args.seed is None else args.seed)
        verdict = "n/a" if result.score is None else ("HALLUCINATED" if result.hallucinated else "ok")
        score = "n/a (empty answer)" if result.score is None else f"{result.score:.3f}"
        print(f"Q: {question}\nA: {result.text}\n   hallucination score {score} -> {verdict}  (stopped at {result.stop_reason})")
        if args.per_token and result.token_scores:
            print("   " + "  ".join(f"{tok!r}:{s:.2f}" for tok, s in zip(result.tokens, result.token_scores)))
        print()


if __name__ == "__main__":
    main()
