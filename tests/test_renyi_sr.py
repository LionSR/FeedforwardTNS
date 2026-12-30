"""Stochastic reconfiguration of density operators with pairs of diagonal samples."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from netket.optimizer.qgt.qgt_jacobian_dense import QGTJacobianDenseT

from netketx.driver._contrasts import Contrasts
from netketx.driver.renyi_sr import renyi_sr


@pytest.mark.parametrize("draws", [32, 192])
def test_solve_matches_netket(draws, ising_density_operator):
    # The same frozen samples exercise both sides of the samples/parameters crossover.
    state, _ = ising_density_operator(chains=8, samples=draws, seed=13, bond_dim=1)
    sr = renyi_sr(0.05)
    assert isinstance(sr, nk.optimizer.SR)
    params, unpack = ravel_pytree(state.parameters)
    force = unpack(
        jax.random.normal(jax.random.key(42), params.shape, dtype=params.dtype)
    )
    actual = sr(state, force)
    qgt = sr.lhs_constructor(state)
    assert qgt.O.shape == (draws // 2 - 1, params.size)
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


def _system(parameters, *, largest=1.0, shift=0.05, dtype=float):
    """A metric of 24 pairs, with derivatives ``largest`` times larger in one of them."""
    rng = np.random.default_rng(7)
    rows, force = rng.normal(size=(24, parameters)), rng.normal(size=parameters)
    rows[0] *= largest
    rows = jnp.array(rows, dtype)
    O = Contrasts(jnp.linalg.norm(rows, axis=1))(rows)
    qgt = QGTJacobianDenseT(O=O, mode="real", diag_shift=shift)
    return qgt, jnp.array(force, dtype), renyi_sr(shift).solver


@pytest.mark.parametrize(("parameters", "largest"), [(12, 1e6), (40, 1e10)])
def test_pair_near_a_zero(parameters, largest):
    """Its huge derivatives must not make a good update count as failed.

    With more parameters than pairs, the residual is even larger than the force.
    """
    qgt, force, solver = _system(parameters, largest=largest)
    update, info = qgt.solve(solver, force)
    _, s, v = np.linalg.svd(qgt.O, full_matrices=False)
    weights = s**2 / (s**2 + qgt.diag_shift)
    exact = (force - v.T @ (weights * (v @ force))) / qgt.diag_shift
    np.testing.assert_allclose(update, exact, rtol=0, atol=1e-3)
    assert (info["relative_residual"] > 1) == (parameters > 24)
    assert not info["solver_failed"]


@pytest.mark.parametrize("parameters", [12, 40])
@pytest.mark.parametrize("largest", [1e3, 1e12])
def test_pair_near_a_zero_in_single_precision(parameters, largest):
    """The other pairs keep their part of the metric next to the huge one, whatever its size."""
    qgt, force, solver = _system(parameters, largest=largest)
    exact, _ = solver(qgt, force)
    single, force, _ = _system(parameters, largest=largest, dtype=jnp.float32)
    update, info = solver(single, force)
    error = jnp.linalg.norm(update - exact) / jnp.linalg.norm(exact)
    assert error < 1e-4
    assert not info["solver_failed"]


@pytest.mark.parametrize(
    ("factor", "failed"),
    [(1.9, False), (2.1, True), (-0.1, True), (np.nan, True)],
)
def test_update_worse_than_zero(factor, failed, monkeypatch):
    """A multiple of the solution beats zero if the factor lies between 0 and 2."""
    qgt, force, solver = _system(12)
    solution, _ = solver(qgt, force)
    monkeypatch.setattr(
        jax.scipy.linalg, "solve_triangular", lambda *_, **__: factor * solution
    )
    assert solver(qgt, force)[1]["solver_failed"] == failed


@pytest.mark.parametrize("shift", [0.0, np.nan, np.inf])
def test_shift(shift):
    with pytest.raises(ValueError, match="positive diagonal shift"):
        renyi_sr(shift)


def test_metric_matches_centered_log_derivatives(ising_density_operator):
    """Independent reference for the P × P measure, including the 1/M weight."""
    state, _ = ising_density_operator(chains=8, samples=32, seed=14, bond_dim=1)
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


@pytest.mark.parametrize("parameters", [12, 40])
def test_solver_multiplies_in_full_precision(parameters):
    """A GPU rounds float32 products to three digits by default, far more than a small shift."""
    qgt, force, solver = _system(parameters)
    qgt = qgt.replace(O=qgt.O.astype(jnp.float32))
    program = str(jax.make_jaxpr(solver)(qgt, force.astype(jnp.float32)))
    full = "precision=(Precision.HIGHEST, Precision.HIGHEST)"
    assert program.count("dot_general[") == program.count(full) > 0
