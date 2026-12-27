"""Fixtures for all tests."""

from pathlib import Path

import jax
import pytest

from netketx import experiment as x
from netketx.experiment import vmc

MAPS = Path("/proc/self/maps")


@pytest.fixture(autouse=True)
def _free_compiled_programs():
    """Every compiled program holds memory maps, and Linux allows a process 65,530."""
    yield
    if MAPS.exists() and MAPS.read_bytes().count(b"\n") > 30_000:
        jax.clear_caches()


@pytest.fixture
def ising_density_operator():
    """Make a string-bond density operator on the open L x L Ising model, and H."""

    def make(L=2, *, chains, samples, seed=3, **ansatz):
        e = x.Experiment(
            problem=x.Ising(L=L, dim=2, J=-1, h=3),
            ansatz=x.BackflowSBDO(
                **(dict(bond_dim=2, initial_overlap=0.6, encoder="none") | ansatz)
            ),
            objective=x.Renyi(beta=0.4),
            sampling=x.Sampling(
                rule="replica", chains=chains, samples=samples, diagonal_samples=samples
            ),
            seed=seed,
        )
        ham, hi, lattice = e.problem.build()
        return vmc.variational_state(e, hi, lattice, ham), ham

    return make
