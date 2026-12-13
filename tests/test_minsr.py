import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from examples.spin_sbs import make_driver
from netketx.driver.renyi_sr import renyi_sr


@pytest.mark.parametrize("draws", [32, 192])
def test_renyi_sr_matches_netket(draws):
    # The same frozen samples exercise both sides of the samples/parameters crossover.
    state = make_driver(
        L=2,
        pattern="lines",
        encoder="bare",
        bond_dim=1,
        beta_r=0.4,
        initial_overlap=0.6,
        chains=8,
        samples=draws,
        seed=13,
        lr=1e-4,
    ).state
    sr = renyi_sr(0.05)
    assert isinstance(sr, nk.optimizer.SR)
    params, unpack = ravel_pytree(state.parameters)
    force = unpack(
        jax.random.normal(jax.random.key(42), params.shape, dtype=params.dtype)
    )
    actual = sr(state, force)
    qgt = sr.lhs_constructor(state)
    assert qgt.O.shape == (draws // 2, params.size)
    np.testing.assert_allclose(qgt.O.mean(0), 0, atol=1e-12)
    # Native parameter-space solve for the very same arbitrary gradient.
    expected, _ = qgt.solve(nk.optimizer.solver.cholesky, force)
    np.testing.assert_allclose(
        ravel_pytree(actual)[0], ravel_pytree(expected)[0], atol=1e-9, rtol=1e-9
    )


def test_shift():
    with pytest.raises(ValueError):
        renyi_sr(0)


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


def test_paired_metric_matches_centered_log_derivatives():
    """Independent reference for the P × P measure, including the 1/M weight."""
    state = make_driver(
        L=2,
        pattern="lines",
        encoder="bare",
        bond_dim=1,
        beta_r=0.4,
        initial_overlap=0.6,
        chains=8,
        samples=32,
        seed=14,
        lr=1e-4,
    ).state
    qgt = renyi_sr(0.05).lhs_constructor(state)
    a, b = jnp.split(state.diagonal.samples, 2, axis=0)
    pairs = jnp.concatenate([a, b], axis=-1).reshape(-1, 8)
    weights, unpack = ravel_pytree(state.parameters)

    def log_r(w):
        return state.model.apply({"params": unpack(w)}, pairs).real

    jac = jax.jacrev(log_r)(weights)
    x = jac - jac.mean(0)
    expected = (x.T @ x) / len(pairs) + 0.05 * jnp.eye(weights.size)
    np.testing.assert_allclose(qgt.to_dense(), expected, atol=1e-10)
