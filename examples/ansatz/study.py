"""Train any netketx ansatz with the spin-SBS driver and validation protocol."""

import sys
from contextlib import redirect_stdout

from examples.spin_sbs.ising import driver_for, system
from examples.spin_sbs.study import fit

from .zoo import build


def experiment(
    ansatz,
    *,
    size=2,
    beta_r=None,
    L=4,
    seed=42,
    steps=100,
    chains=16,
    samples=512,
    validation=2048,
    lr=None,
    shift=0.05,
    minsr=True,
):
    """One fixed-budget run on the open square Ising model. beta_r selects Rényi VMC."""
    if lr is None:
        lr = 0.02 if beta_r is None else 0.002
    training = dict(chains=chains, samples=samples, lr=lr, shift=shift, minsr=minsr)
    config = dict(ansatz=ansatz, size=size, beta_r=beta_r, L=L, seed=seed, **training)
    _, hilbert, _ = system(L)
    model = build(ansatz, hilbert, size, mixed=beta_r is not None)
    with redirect_stdout(sys.stderr):
        driver = driver_for(model, L=L, beta_r=beta_r, seed=seed, **training)
    return dict(
        config=dict(**config, steps=steps, validation=validation),
        **fit(driver, L=L, steps=steps, seed=seed, validation=validation),
    )
