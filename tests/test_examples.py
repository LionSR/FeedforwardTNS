"""The examples run with the present library and respect the variational principle."""

import netket as nk
import numpy as np
import pytest

from examples.ansatz.compare import exact, ising
from examples.spin_sbs import study


def test_exact_free_energy_is_the_lowest_minimum():
    """At β = 0.3841 the free energy of four sites has two minima of similar depth."""
    energies = nk.exact.full_ed(ising(2).build()[0])
    cutoffs = np.linspace(energies[0] + 0.01, energies[-1] + 40, 40001)
    p = np.maximum(cutoffs[:, None] - energies, 0)
    p /= p.sum(axis=1, keepdims=True)
    for beta in (0.05, 0.3841, 1.0):
        values = beta * (p @ energies) + np.log((p**2).sum(axis=1))
        np.testing.assert_allclose(exact(2, beta), values.min(), rtol=1e-6)
    np.testing.assert_allclose(exact(3, 0.0), -9 * np.log(2))


# The bounds lie below the excess after one update: 0.03 without and 0.36 with beta.
@pytest.mark.parametrize(("beta", "bound"), [(None, 0.02), (0.4, 0.32)])
def test_backflow_study(beta, bound, tmp_path):
    rows = study(
        beta,
        models=[dict(encoder="graph", bond_dim=2)],
        seeds=(1,),
        steps=20,
        samples=64,
        validation=256,
        root=tmp_path,
    )
    assert -0.05 < rows["excess"].item() < bound
