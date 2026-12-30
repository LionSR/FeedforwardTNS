"""String-bond states with and without backflow on the open L x L Ising model."""

from collections.abc import Sequence

import pandas as pd

from netketx import experiment as x

from ..ansatz import compare, exact

MODELS = (
    dict(encoder="none", bond_dim=2),
    dict(encoder="none", bond_dim=4),
    dict(encoder="dense", bond_dim=2),
    dict(encoder="graph", bond_dim=2),
)


def study(
    beta: float | None = None,
    *,
    models: Sequence[dict] = MODELS,
    L: int = 3,
    seeds: Sequence[int] = (42, 43, 44),
    steps: int = 400,
    validation: int = 32768,
    **options,
) -> pd.DataFrame:
    """One row per model and seed: values per site, and ``zz`` per bond.

    ``excess`` is the distance of the minimized quantity from its exact minimum: of
    the energy, or with ``beta`` of the free energy βE − S₂. ``error`` is its
    statistical error. ``options`` go to ``examples.ansatz.compare``.
    """
    thermal = beta is not None
    if thermal:
        ansaetze = [x.BackflowSBDO(initial_overlap=0.6, **model) for model in models]
    else:
        ansaetze = [x.BackflowSBS(**model) for model in models]
    minimum = exact(L, beta)
    runs = compare(
        beta, ansaetze, L=L, seeds=seeds, steps=steps, validation=validation, **options
    )
    minimized = runs["FreeEnergy" if thermal else "Energy"]
    sites, bonds = L**2, 2 * L * (L - 1)
    return pd.DataFrame(
        dict(
            beta=beta,
            L=L,
            encoder=runs["ansatz.encoder"],
            bond_dim=runs["ansatz.bond_dim"],
            parameters=runs["parameters"],
            seed=runs["seed"],
            step=runs["step"],
            excess=(minimized - minimum) / sites,
            error=runs["error"] / sites,
            energy=runs["Energy"] / sites,
            entropy=runs["Entropy"] / sites if thermal else 0.0,
            mx=runs["mx"] / sites,
            zz=runs["czz"] / bonds,
        )
    )
