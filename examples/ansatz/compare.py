"""Train ansätze on the open L x L Ising model and tabulate them with exact results.

The model is ferromagnetic with a strong transverse field: J = -1, h = 3.
"""

from collections.abc import Sequence
from itertools import product
from pathlib import Path

import netket as nk
import numpy as np
import pandas as pd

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


def _evaluation(run: x.Run, samples: int) -> dict:
    """The measurements of ``run``; stored ones of this step and ``samples`` are reused."""
    stored = run.evaluation
    same = stored.get("step") == run.step and stored.get("samples") == samples
    if same and stored["diagonal_samples"] in (None, samples):
        return stored
    return x.evaluate(run, samples=samples, diagonal_samples=samples)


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
    evaluations = [_evaluation(run, validation) for run in runs]
    table = x.table(runs)
    table["parameters"] = [nk.jax.tree_size(r.variables()["params"]) for r in runs]
    key = "FreeEnergy" if thermal else "Energy"
    table["error"] = [e["values"][key]["Sigma"] for e in evaluations]
    return table


def exact(L: int = 4, beta: float | None = None, levels: int = 100) -> float:
    """The ground-state energy, or the smallest βE − S₂ of all density operators.

    The latter belongs to a state ∝ max(μ − H, 0). Let it contain the lowest n levels,
    and let m and v be the mean and the variance of these n energies. Then
    μ = m + (1 + r) / β with r² = 1 − β²v, and the value is βm − 1 + r − ln(n (1 + r) / 2).
    More than one n can give a minimum, so all are compared.

    If the model has more than ``levels`` states, only the lowest ``levels`` energies
    are computed. A best state that contains all of them raises an error. A lower minimum
    with more levels is not seen; for L = 4 and β = 0.4 the full spectrum has none.
    """
    ham, hi, _ = ising(L).build()
    if beta is None:
        return float(nk.exact.lanczos_ed(ham, k=1)[0])
    if beta == 0:
        return -hi.size * float(np.log(2))  # all states have the same weight
    complete = hi.n_states <= levels
    energies = nk.exact.full_ed(ham) if complete else nk.exact.lanczos_ed(ham, k=levels)
    n = np.arange(1, len(energies) + 1)
    mean = np.cumsum(energies) / n
    r_squared = 1 - beta**2 * (np.cumsum(energies**2) / n - mean**2)
    r = np.sqrt(np.maximum(r_squared, 0))
    is_state = (r_squared >= 0) & (beta * (energies - mean) <= 1 + r)  # μ ≥ level n
    values = np.where(is_state, beta * mean - 1 + r - np.log(n * (1 + r) / 2), np.inf)
    if not complete and values.argmin() == levels - 1:
        raise ValueError(f"β = {beta} needs more than {levels} levels.")
    return float(values.min())
