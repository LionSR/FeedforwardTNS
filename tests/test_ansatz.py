"""Every registered ansatz takes a finite SR update with NetKet's native states."""

import jax
import numpy as np
import pytest

from examples.ansatz import MIXED, PURE, build
from examples.spin_sbs.ising import driver_for, system

CASES = [(name, None) for name in PURE] + [(name, 0.4) for name in MIXED]


@pytest.mark.parametrize(("name", "beta_r"), CASES, ids=[c[0] for c in CASES])
def test_sr_step(name, beta_r):
    L = 4
    _, hilbert, _ = system(L)
    model = build(name, hilbert, 2, mixed=beta_r is not None)
    driver = driver_for(
        model, L=L, beta_r=beta_r, chains=8, samples=32, seed=0, lr=1e-3, minsr=True
    )
    before = driver.state.parameters
    driver.run(n_iter=1, show_progress=False)
    after = jax.tree.leaves(driver.state.parameters)
    assert all(np.isfinite(p).all() for p in after)
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(after, jax.tree.leaves(before), strict=True)
    )


def test_unknown_kind():
    with pytest.raises(ValueError, match="not a mixed ansatz"):
        build("MPSOpen", system(3)[1], 2, mixed=True)
