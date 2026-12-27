from pathlib import Path

import pandas as pd
import tyro

from .study import study


def main(
    L: tuple[int, ...] = (3,),
    beta: float = 0.4,
    seeds: tuple[int, ...] = (42, 43, 44),
    steps: int = 400,
    save: Path | None = None,
):
    """Compare string-bond states with and without backflow.

    Prints how far the energy of the ground states and the free energy βE − S₂ of
    the Rényi-2 states are above their exact minimum, as the mean and the standard
    deviation over the seeds. --save writes one row per run to a CSV file.
    """
    rows = pd.concat(
        [
            study(objective, L=size, seeds=seeds, steps=steps)
            for objective in (None, beta)
            for size in L
        ],
        ignore_index=True,
    )
    if save is not None:
        rows.to_csv(save, index=False, float_format="%.6g")
    model = ["beta", "L", "encoder", "bond_dim", "parameters"]
    groups = rows.groupby(model, dropna=False, sort=False)["excess"]
    print(groups.agg(["mean", "std"]).reset_index().to_string(index=False))


tyro.cli(main)
