"""Train every ansatz family on the open L x L Ising model and tabulate them."""

from pathlib import Path

import netket as nk
import pandas as pd

from netketx import experiment as x

SMALLEST = {"bond_dim": 2, "width": 2}


def _smallest(family: type[x.Ansatz]) -> x.Ansatz:
    return family(
        **{k: v for k, v in SMALLEST.items() if k in family.__struct_fields__}
    )


PURE = tuple(_smallest(f) for f in x.FAMILIES if not f.mixed)
MIXED = tuple(_smallest(f) for f in x.FAMILIES if f.mixed)


def compare(
    beta: float | None = None,
    L: int = 4,
    steps: int = 100,
    samples: int = 512,
    validation: int = 2048,
    root: Path = x.ROOT,
) -> pd.DataFrame:
    """Ground states, or Rényi-2 states at inverse temperature ``beta``.

    The Ising model is ferromagnetic with a strong transverse field
    (J = -1, h = 3); SR with shift 0.05 drives every family, MinSR for pure states.
    """
    thermal = beta is not None
    base = x.Experiment(
        problem=x.Ising(L=L, dim=2, J=-1.0, h=3.0),
        objective=x.Renyi(beta=beta) if thermal else x.GroundState(),
        sampling=x.Sampling(
            rule="replica" if thermal else "local",
            chains=16,
            samples=samples,
            diagonal_samples=samples,
        ),
        optimizer=x.SR(
            lr=0.002 if thermal else 0.02, diag_shift=0.05, minsr=not thermal
        ),
        steps=steps,
    )
    runs = [
        x.train(x.replace(base, ansatz=a), root=root)
        for a in (MIXED if thermal else PURE)
    ]
    for run in runs:
        x.evaluate(run, samples=validation, diagonal_samples=validation)
    return x.table(runs)


def exact_energy(L: int = 4) -> float:
    ham, _, _ = x.Ising(L=L, dim=2, J=-1.0, h=3.0).build()
    return float(nk.exact.lanczos_ed(ham, k=1)[0])
