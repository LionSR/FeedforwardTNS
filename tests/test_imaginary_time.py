"""Validate the mixed-state evolution against dense matrix calculations."""

import jax
import jax.numpy as jnp
import msgspec
import netket as nk
import numpy as np
import pytest
from scipy.linalg import expm

from netketx import experiment as x
from netketx.driver.imaginary_time import (
    _bond_generator,
    _generator,
    _ising_mpdo,
    _prior,
    _project,
    _solve,
)
from netketx.experiment import vmc
from netketx.operator.bonds import bond_matrices


def basis_pairs(hi):
    return nk.hilbert.DoubledHilbert(hi).all_states()


def matrix(model, variables, pairs):
    raw = np.asarray(model.apply(variables, pairs))
    n = int(np.sqrt(raw.size))
    return raw.reshape(n, n)


def gibbs(ham, beta):
    raw = expm(-beta * np.asarray(ham.to_dense()))
    return raw / raw.trace()


@pytest.mark.parametrize("zeros", [False, True])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
@pytest.mark.parametrize("name", ["ising", "heisenberg", "complex"])
def test_nearest_neighbour_action(name, dtype, zeros):
    """Also at the exact identity, where all off-diagonal entries of ρ vanish."""
    n = 4
    hi = nk.hilbert.Spin(0.5, n)
    chain, spin = nk.graph.Chain(n, pbc=False), nk.operator.spin
    ham = {
        "ising": lambda: nk.operator.IsingJax(hi, chain, h=1.3),
        "heisenberg": lambda: nk.operator.Heisenberg(hi, chain) + 0.4,
        "complex": lambda: (
            spin.sigmay(hi, 0) @ spin.sigmaz(hi, 1)
            + spin.sigmaz(hi, 1) @ spin.sigmay(hi, 0)
            + spin.sigmax(hi, 2) @ spin.sigmay(hi, 3)
            + spin.sigmay(hi, 3)
        ),
    }[name]()
    problem = x.Ising(L=n)
    ansatz = x.MPDO(bond_dim=2, dtype=dtype)
    model = ansatz.module(problem, hi, log=False)
    pairs = basis_pairs(hi)
    variables = model.init(jax.random.key(42), pairs)
    if zeros:
        ansatz = x.MPDO(bond_dim=1, dtype=dtype)
        model = ansatz.module(problem, hi, log=False)
        params = model.init(jax.random.key(42), pairs)["params"]
        variables = {"params": ansatz.identity(params, problem)}
    rho = matrix(model, variables, pairs)
    if zeros:
        assert np.count_nonzero(rho) == len(rho)
    h = np.asarray(ham.to_dense())
    action = _bond_generator(model, variables, bond_matrices(ham), pairs)
    np.testing.assert_allclose(action, ((h @ rho + rho @ h) / 2).ravel(), atol=1e-12)


@pytest.mark.parametrize(
    "problem", [x.Ising(L=3), x.Ising(L=3, pbc=True), x.Ising(L=2, dim=2)]
)
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_ising_action(problem, dtype):
    """On a chain, and on a ring and a square, where some couplings connect distant sites."""
    ham, hi, _ = problem.build()
    model = x.MPDO(bond_dim=2, dtype=dtype).module(problem, hi, log=False)
    pairs = basis_pairs(hi)
    variables = model.init(jax.random.key(42), pairs)
    value, action = jax.jit(lambda v: _ising_mpdo(model, v, ham, pairs, model.apply))(
        variables
    )
    rho = matrix(model, variables, pairs)
    h = np.asarray(ham.to_dense())
    np.testing.assert_allclose(value, rho.ravel(), atol=1e-12)
    np.testing.assert_allclose(action, ((h @ rho + rho @ h) / 2).ravel(), atol=1e-12)


def test_hermitian_action_with_complex_hamiltonian():
    problem = x.Ising(L=2)
    hi = problem.hilbert()
    ham = (
        nk.operator.spin.sigmay(hi, 0) + nk.operator.spin.sigmaz(hi, 1)
    ).to_jax_operator()
    pairs = basis_pairs(hi)
    model = x.MPDO(bond_dim=2, dtype="complex128").module(problem, hi, log=False)
    variables = model.init(jax.random.key(42), pairs)
    rho = matrix(model, variables, pairs)
    h = np.asarray(ham.to_dense())
    np.testing.assert_allclose(
        _generator(ham, lambda s: model.apply(variables, s), pairs),
        ((h @ rho + rho @ h) / 2).ravel(),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("dtype", "amplitudes", "matrix_free"),
    [("float64", "log", False), ("complex128", "raw", True)],
)
def test_cools_from_exact_identity(dtype, amplitudes, matrix_free, tmp_path):
    problem = x.Ising(L=2, J=0.0)
    e = x.Experiment(
        problem=problem,
        ansatz=x.MPDO(bond_dim=1, dtype=dtype),
        objective=x.ImaginaryTime(matrix_free=matrix_free),
        optimizer=x.SR(lr=0.01, diag_shift=1e-4),
        start=x.Identity(),
        amplitudes=amplitudes,
        sampling=x.Sampling(chains=4, samples=512, diagonal_samples=32),
        steps=5,
    )
    ham, hi, lattice = problem.build()
    if dtype == "complex128":
        # A real model cannot develop these imaginary off-diagonals.
        ham = (
            nk.operator.spin.sigmay(hi, 0) + nk.operator.spin.sigmax(hi, 1)
        ).to_jax_operator()
    state = vmc.variational_state(e, hi, lattice, ham)
    vmc.start(e, state, tmp_path)
    raw = e.ansatz.module(problem, hi, log=False)
    pairs = basis_pairs(hi)
    rho = matrix(raw, state.variables, pairs)
    np.testing.assert_allclose(rho / rho.trace(), np.eye(4) / 4, atol=1e-14)
    driver = vmc.driver(e, state, ham)
    driver.run(n_iter=e.steps, show_progress=False)
    assert driver.t == pytest.approx(0.05)
    rho = matrix(raw, state.variables, pairs)
    rho = rho / rho.trace()
    np.testing.assert_allclose(rho, gibbs(ham, driver.t), atol=5e-5)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(rho).min() > 0


def test_ndm_cools_with_generic_sparse_operator(tmp_path):
    problem = x.Ising(L=3)
    e = x.Experiment(
        problem=problem,
        ansatz=x.NDM(),
        objective=x.ImaginaryTime(),
        optimizer=x.SR(lr=0.01, diag_shift=0.001),
        start=x.Identity(),
        sampling=x.Sampling(chains=4, samples=1024, diagonal_samples=32),
    )
    ham, hi, lattice = problem.build()
    state = vmc.variational_state(
        e, hi, lattice, ham, x.Resources(chunk_size_gradient=64)
    )
    vmc.start(e, state, tmp_path)
    driver = vmc.driver(e, state, ham)
    driver.run(n_iter=5, show_progress=False)
    raw = e.ansatz.module(problem, hi, log=False)
    rho = matrix(raw, state.variables, basis_pairs(hi))
    np.testing.assert_allclose(rho / rho.trace(), gibbs(ham, 0.05), atol=0.005)


def test_dense_and_cg_agree_with_complex_tangents():
    problem = x.Heisenberg(L=3)
    ham, hi, _ = problem.build()
    model = x.MPDO(bond_dim=2, dtype="complex128").module(problem, hi, log=False)
    pairs, weights = _prior(hi, jax.random.key(12), 66)
    variables = model.init(jax.random.key(42), pairs)
    args = (model, variables, ham, pairs, weights, 0.003, 0.02, 2, 16)
    # The step does not depend on how the generator is evaluated.
    dense, finite_direct = _project(*args, matrix_free=False)
    cg, finite_cg = _project(*args, matrix_free=True, bonds=bond_matrices(ham))
    assert finite_direct
    assert finite_cg
    a, _ = jax.flatten_util.ravel_pytree(dense)
    b, _ = jax.flatten_util.ravel_pytree(cg)
    assert np.linalg.norm(a - b) < 1e-3 * np.linalg.norm(a)


def test_float32_rank_deficient_gram_keeps_damping():
    jac = jnp.array([[2, 2], [0, 0], [0, 0]], dtype=jnp.float32)
    rhs = jnp.array([1, 0, 0], dtype=jnp.float32)
    shift = 1e-7
    np.testing.assert_allclose(
        _solve(jac, rhs, shift), [2 / (8 + shift)] * 2, atol=1e-8
    )


@pytest.mark.parametrize("matrix_free", [False, True])
@pytest.mark.parametrize(
    "dtypes", [("float32", "float64"), ("complex64", "complex128")]
)
def test_small_amplitudes_match_double_precision_projection(matrix_free, dtypes):
    # rho(s,s) = 2**-64: values are representable, but their squares are not normal.
    problem = x.Ising(L=8, dim=2, J=0.0)
    ham, hi, _ = problem.build()
    pairs, weights = _prior(hi, jax.random.key(12), 74)
    changes = []
    for dtype in dtypes:
        ansatz = x.MPDO(bond_dim=1, dtype=dtype)
        model = ansatz.module(problem, hi, log=False)
        variables = model.init(jax.random.key(42), pairs)
        params = ansatz.identity(variables["params"], problem)
        delta, finite = _project(
            model,
            {"params": params},
            ham,
            pairs,
            weights,
            0.003,
            0.01,
            1,
            16,
            matrix_free,
        )
        assert finite
        changes.append(jax.flatten_util.ravel_pytree(delta)[0])
    assert np.linalg.norm(changes[1]) > 0.001
    np.testing.assert_allclose(*changes, atol=2e-6)


def test_prior_support_in_fixed_magnetization_sector():
    hi = x.Heisenberg(L=4, total_sz=0).hilbert()
    pairs, weights = _prior(hi, jax.random.key(42), 4096)
    left, right = np.split(np.asarray(pairs), 2, axis=1)
    np.testing.assert_array_equal(left.sum(axis=1), 0)
    np.testing.assert_array_equal(right.sum(axis=1), 0)
    distance = (left != right).sum(axis=1)
    assert set(distance) == {0, 2, 4}
    np.testing.assert_allclose(weights, hi.size ** (distance / 2))
    # Multiplicity of the Hamming shells is (1, 4, 1) at fixed row.
    q = np.array([1.0, 4 / 4**2, 1 / 4**4])
    np.testing.assert_allclose(
        np.bincount(distance)[::2] / len(distance), q / q.sum(), atol=0.02
    )


@pytest.mark.parametrize("matrix_free", [False, True])
def test_auto_chunk(matrix_free, tmp_path):
    e = x.Experiment(
        problem=x.Ising(L=3),
        ansatz=x.MPDO(bond_dim=2),
        objective=x.ImaginaryTime(matrix_free=matrix_free),
        optimizer=x.SR(lr=0.01, diag_shift=0.001),
        start=x.Identity(),
        sampling=x.Sampling(chains=4, samples=64, diagonal_samples=32),
        steps=1,
    )
    assert x.train(e, root=tmp_path, resources=x.Resources(auto_chunk=True)).step == 1


def test_checkpoint_resume_and_evaluate(tmp_path):
    e = x.Experiment(
        problem=x.Ising(L=3, J=0.0),
        ansatz=x.MPDO(bond_dim=1),
        objective=x.ImaginaryTime(),
        optimizer=x.SR(lr=0.01, diag_shift=1e-4),
        start=x.Identity(),
        sampling=x.Sampling(chains=4, samples=128, diagonal_samples=32),
        steps=4,
    )
    assert msgspec.json.decode(msgspec.json.encode(e), type=x.Experiment) == e
    uninterrupted = x.train(e, root=tmp_path / "uninterrupted")
    run = x.train(x.replace(e, steps=2), root=tmp_path / "resume")
    assert x.train(e, root=tmp_path / "resume") == run
    assert run.step == 4
    np.testing.assert_allclose(run.history["Beta"]["value"], np.arange(4) * 0.01)
    assert run.history["mx"]["iters"] == [0, 1, 2, 3]
    for a, b in zip(
        jax.tree.leaves(uninterrupted.variables()),
        jax.tree.leaves(run.variables()),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    result = x.evaluate(run, samples=64, diagonal_samples=64)
    assert result["beta"] == pytest.approx(0.04)
    assert {"Energy", "Purity", "Entropy"} <= result["values"].keys()
    assert "FreeEnergy" not in result["values"]
