"""Train netketx ansätze on the open square Ising model; add --beta-r for Rényi VMC.

Without names, every ansatz of the selected kind runs. One JSON record per run.
"""

import argparse
import json
from itertools import product

from .study import experiment
from .zoo import MIXED, PURE


def main():
    parser = argparse.ArgumentParser(description=__doc__, suggest_on_error=True)
    parser.add_argument(
        "ansatz", nargs="*", choices=[*PURE, *MIXED], help="Default: every ansatz."
    )
    parser.add_argument("--list", action="store_true", help="List the ansätze.")
    parser.add_argument("--size", nargs="+", type=int, default=[2])
    parser.add_argument("--seed", nargs="+", type=int, default=[42])
    parser.add_argument("--beta-r", type=float)
    parser.add_argument("--L", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--validation", type=int, default=2048)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--shift", type=float, default=0.05)
    parser.add_argument(
        "--sgd", dest="minsr", action="store_false", help="Use plain SGD instead of SR."
    )
    args = vars(parser.parse_args())
    if args.pop("list"):
        print("pure: ", *PURE)
        print("mixed:", *MIXED, "(with --beta-r)")
        return
    table = PURE if args["beta_r"] is None else MIXED
    names = args.pop("ansatz") or [*table]
    if wrong := [name for name in names if name not in table]:
        hint = "drop --beta-r" if table is MIXED else "add --beta-r"
        parser.error(f"{', '.join(wrong)}: wrong kind of ansatz; {hint}.")
    for name, size, seed in product(names, args.pop("size"), args.pop("seed")):
        record = experiment(name, size=size, seed=seed, **args)
        print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
