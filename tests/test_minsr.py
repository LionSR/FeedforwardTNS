import jax
import jax.numpy as jnp
import numpy as np
import pytest
from examples.spin_sbs import make_driver
from netketx.driver.renyi_sr import RenyiMinSR, shifted_dual_solve


def test_dual_with_arbitrary_gradient():
    # Rectangular, rank deficient, and g need not be a pure-state SR force.
    x = jax.random.normal(jax.random.key(42), (5, 23), dtype=jnp.float64)
    x -= x.mean(0)
    g = jax.random.normal(jax.random.key(11), (23,), dtype=jnp.float64)
    u = shifted_dual_solve(x, g, 0.05)
    np.testing.assert_allclose(x.T @ (x @ u) + 0.05 * u, g, atol=1e-10)
    np.testing.assert_allclose(shifted_dual_solve(0 * x, g, 0.05), g / 0.05)
    with pytest.raises(ValueError):
        RenyiMinSR(0)


@pytest.mark.parametrize("beta_r", [None, 0.4])
def test_minsr_step(beta_r):
    d = make_driver(
        L=3,
        pattern="lines",
        encoder="graph",
        bond_dim=2,
        beta_r=beta_r,
        chains=8,
        samples=32,
        seed=3,
        lr=1e-4,
        minsr=True,
    )
    before = d.state.parameters["projection"]
    d.run(n_iter=1, show_progress=False)
    after = d.state.parameters["projection"]
    assert np.isfinite(after).all() and not np.array_equal(before, after)
