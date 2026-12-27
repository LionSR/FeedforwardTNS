"""Train ansätze on the open L x L Ising model and tabulate them with exact results.

The model is ferromagnetic with a strong transverse field: J = -1, h = 3.
"""

from collections.abc import Sequence
from itertools import product
from pathlib import Path

import netket as nk
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from netketx import experiment as x

SMALLEST = {"bond_dim": 2, "width": 2, "initial_overlap": 0.6}
"""The overlap belongs to the backflow density operator. Without it ρ(s, s') starts
almost at zero for s ≠ s'. Its logarithm then has very large derivatives, so SR makes
only small steps."""


def _smallest(family: type[x.Ansatz]) -> x.Ansatz:
    return family(
        **{k: v for k, v in SMALLEST.items() if k in family.__struct_fields__}
    )


PURE = tuple(_smallest(f) for f in x.FAMILIES if not f.mixed)
MIXED = tuple(_smallest(f) for f in x.FAMILIES if f.mixed)


def ising(L: int) -> x.Ising:
    return x.Ising(L=L, dim=2, J=-1.0, h=3.0)


def compare(
    beta: float | None = None,
    ansaetze: Sequence[x.Ansatz] | None = None,
    *,
    L: int = 4,
    seeds: Sequence[int] = (0,),
    steps: int = 100,
    samples: int = 512,
    validation: int = 2048,
    root: Path = x.ROOT,
) -> pd.DataFrame:
    """Ground states, or Rényi-2 states at inverse temperature ``beta``.

    Without ``ansaetze``, every family of the catalogue at its smallest size, which
    needs ``L`` of at least 4. All of them use SR with rate 0.02 and shift 0.05, the
    pure states as MinSR. ``error`` is the statistical error of the minimized
    ``Energy`` or ``FreeEnergy``.
    """
    thermal = beta is not None
    base = x.Experiment(
        problem=ising(L),
        objective=x.Renyi(beta=beta) if thermal else x.GroundState(),
        ansatz=MIXED[0] if thermal else PURE[0],
        sampling=x.Sampling(
            rule="replica" if thermal else "local",
            chains=16,
            samples=samples,
            diagonal_samples=samples,
        ),
        optimizer=x.SR(lr=0.02, diag_shift=0.05, minsr=not thermal),
        steps=steps,
    )
    if ansaetze is None:
        ansaetze = MIXED if thermal else PURE
    runs = [
        x.train(x.replace(base, ansatz=ansatz, seed=seed), root=root)
        for ansatz, seed in product(ansaetze, seeds)
    ]
    evaluations = [
        x.evaluate(run, samples=validation, diagonal_samples=validation) for run in runs
    ]
    table = x.table(runs)
    table["parameters"] = [nk.jax.tree_size(r.variables()["params"]) for r in runs]
    key = "FreeEnergy" if thermal else "Energy"
    table["error"] = [e["values"][key]["Sigma"] for e in evaluations]
    return table


def exact(L: int = 4, beta: float | None = None, levels: int = 100) -> float:
    """The ground-state energy, or the smallest βE − S₂ of all density operators.

    The latter belongs to ρ ∝ w(H) with w(E) = max(μ − E, 0) and β Σ w² = 2 Σ w, so
    it depends only on the levels below μ. More than ``levels`` of them raise an error.
    """
    ham, hi, _ = ising(L).build()
    if beta is None:
        return float(nk.exact.lanczos_ed(ham, k=1)[0])
    if hi.n_states <= levels:
        energies = nk.exact.full_ed(ham)
        highest = energies[-1] + 2 / beta  # here w ≥ 2 / β for all levels
    else:
        energies = nk.exact.lanczos_ed(ham, k=levels)
        highest = energies[-1]

    def weights(mu):
        return np.maximum(mu - energies, 0)

    def excess(mu):
        w = weights(mu)
        return beta * (w @ w) - 2 * w.sum()

    if excess(highest) < 0:
        raise ValueError(f"β = {beta} needs more than {levels} levels.")
    w = weights(brentq(excess, energies[0] + 1e-6, highest))
    p = w / w.sum()
    return float(beta * (p @ energies) + np.log(p @ p))
