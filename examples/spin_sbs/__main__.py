"""Train and validate spin SBS on the open square Ising model. Add --beta-r for Rényi VMC."""

import argparse
import json

from .study import experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoder", nargs="+", choices=["bare", "mlp", "graph"], default=["graph"]
    )
    parser.add_argument("--seed", nargs="+", type=int, default=[42])
    parser.add_argument("--beta-r", type=float)
    parser.add_argument("--L", type=int, default=3)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--validation", type=int, default=2048)
    parser.add_argument("--initial-overlap", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument(
        "--pattern", choices=["lines", "loops", "diagonals", "snakes"], default="lines"
    )
    parser.add_argument("--bond-dim", type=int, default=2)
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--shift", type=float, default=0.05)
    parser.add_argument(
        "--sgd", dest="minsr", action="store_false", help="Use plain SGD instead of SR."
    )
    parser.add_argument(
        "--benchmark",
        metavar="BLOCKS",
        type=int,
        default=0,
        help="Time BLOCKS groups of --steps updates instead of measuring a frozen state.",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Run fresh-chain NetKet diagnostics after validation.",
    )
    parser.add_argument(
        "--auto-chunk",
        action="store_true",
        help="Tune NetKet ground-state chunk sizes before training.",
    )
    parser.add_argument(
        "--log-prefix", help="Append NetKet per-step logs to PREFIX.log for one run."
    )
    args = vars(parser.parse_args())
    if args["log_prefix"] and len(args["encoder"]) * len(args["seed"]) != 1:
        parser.error("Use a separate log prefix for each run.")
    seeds = args.pop("seed")
    for encoder in args.pop("encoder"):
        for seed in seeds:
            record = experiment(encoder=encoder, seed=seed, **args)
            print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
