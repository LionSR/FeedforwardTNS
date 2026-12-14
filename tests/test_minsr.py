import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from examples.spin_sbs import make_driver
from examples.spin_sbs.ising import _solve_ntk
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
    residual = ravel_pytree(qgt @ actual)[0] - ravel_pytree(force)[0]
    np.testing.assert_allclose(
        sr.info["residual"], jnp.linalg.norm(residual), atol=1e-12
    )
    np.testing.assert_allclose(
        sr.info["relative_residual"],
        jnp.linalg.norm(residual) / jnp.linalg.norm(ravel_pytree(force)[0]),
        atol=1e-12,
    )
    assert sr.info["residual"] < 1e-9
    assert not sr.info["solver_failed"]


def _driver(beta_r, shift=0.05):
    return make_driver(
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
        shift=shift,
    )


@pytest.mark.parametrize("shift", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_shift(shift):
    with pytest.raises(ValueError, match="positive diagonal shift"):
        renyi_sr(shift)
    with pytest.raises(ValueError, match="positive diagonal shift"):
        _driver(None, shift)


@pytest.mark.parametrize("pivot", [0.0, -1.0])
def test_failed_ntk_cholesky(pivot):
    kernel = jnp.diag(jnp.array([1.0, pivot]))
    result, info = jax.jit(_solve_ntk)(kernel, jnp.ones(2))
    assert info["solver_failed"]
    assert not jnp.isfinite(result).all()


@pytest.mark.parametrize("beta_r", [None, 0.4])
def test_minsr_step(beta_r):
    d = _driver(beta_r)
    before = d.state.parameters["projection"]
    d.run(n_iter=1, show_progress=False)
    info = d.info if beta_r is None else d.preconditioner.info
    assert not info["solver_failed"]
    assert "solver_fallback" not in info
    after = d.state.parameters["projection"]
    assert np.isfinite(after).all() and not np.array_equal(before, after)


@pytest.mark.parametrize("beta_r", [None, 0.4])
def test_failed_solve_does_not_update_parameters(monkeypatch, beta_r):
    from examples.spin_sbs import ising

    def failed(kernel, rhs, *, x0=None):
        return jnp.full_like(rhs, jnp.nan), {"solver_failed": jnp.array(True)}

    monkeypatch.setattr(ising, "_solve_ntk", failed)
    d = _driver(beta_r)
    if beta_r is not None:
        d.preconditioner.solver = failed
    before = ravel_pytree(d.state.parameters)[0]
    with pytest.raises(FloatingPointError, match="SR solve failed"):
        d.run(n_iter=1, show_progress=False)
    assert d.step_count == 0
    np.testing.assert_array_equal(ravel_pytree(d.state.parameters)[0], before)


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
