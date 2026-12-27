"""Energies of density matrices in one contraction against the sum over connected elements."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

from netketx.models import (
    Lifted2DSBDO,
    Lines2DSBDO,
    MPDOOpen,
    MPDOPeriodic,
    SnakeSBDO,
)
from netketx.operator.bonds import bond_matrices
from netketx.vqs import MCMixedState, MCMixedStateRho
from netketx.vqs.mc_mixed_state import connected, expect, free_energy_grad


def _operator(name, hi):
    n = hi.size
    chain = nk.graph.Chain(n, pbc=False)
    if name == "ising":
        return nk.operator.IsingJax(hi, chain, h=0.7, J=-1.3)
    sx, sy, sz = (
        [getattr(nk.operator.spin, f"sigma{a}")(hi, i) for i in range(n)] for a in "xyz"
    )
    # Terms without any symmetry between the two sites, on every site and bond.
    op = nk.operator.LocalOperator(
        hi, 0.3, dtype=complex if name == "complex" else float
    )
    op += sum((0.2 + 0.1 * i) * sx[i] - 0.4 * i * sz[i] for i in range(n))
    op += sum((1 + i) * sx[i] @ sz[i + 1] + sz[i] @ sz[i + 1] for i in range(n - 1))
    if name == "complex":
        op += sum(sy[i] @ sx[i + 1] + 0.5 * sy[i] for i in range(n - 1))
    return op.to_jax_operator()


def _state(model, log, chunk, hi=None):
    hi = hi or model.hilbert
    return (MCMixedState if log else MCMixedStateRho)(
        nk.sampler.MetropolisLocal(nk.hilbert.DoubledHilbert(hi), n_chains=4),
        model,
        sampler_diag=nk.sampler.MetropolisLocal(hi, n_chains=4),
        n_samples=16,
        n_samples_diag=32,
        n_discard_per_chain=0,
        chunk_size=chunk,
        seed=3,
    )


def _check(monkeypatch, state, op, kernel, tol):
    """Values and gradients agree with those of all connected configurations."""
    rule, _ = connected.local_rule(state.model, op)
    assert rule.func is kernel

    def evaluate():
        local = state.local_estimators(op).data
        return local, state.expect(op), *state.expect_and_grad_operator(op)

    found = evaluate()
    # Gradients of real parameters skip the imaginary part that the force keeps.
    _, force = state.expect_and_forces_operator(op)
    same_part = free_energy_grad.to_grad(force, state.parameters)
    for module in (expect, free_energy_grad):
        monkeypatch.setattr(module, "local_rule", lambda model, op: None)
    expected = evaluate()

    def close(x, y):
        np.testing.assert_allclose(x, y, rtol=tol, atol=tol)
        assert jnp.asarray(x).dtype == jnp.asarray(y).dtype

    for x, y in zip(found[1:3], expected[1:3], strict=True):
        close(x.mean, y.mean)
        close(x.variance, y.variance)
    close(found[0], expected[0])
    jax.tree.map(close, found[3], expected[3])
    jax.tree.map(close, found[3], same_part)


@pytest.mark.parametrize("name", ["ising", "real", "complex"])
@pytest.mark.parametrize("n", [2, 5])
def test_bond_matrices(name, n):
    hi = nk.hilbert.Spin(0.5, n)
    op = _operator(name, hi)
    bonds = list(bond_matrices(op).reshape(n - 1, 4, 4))
    rebuilt = nk.operator.LocalOperator(hi, bonds, [(i, i + 1) for i in range(n - 1)])
    np.testing.assert_allclose(rebuilt.to_dense(), op.to_dense(), atol=1e-12)


@pytest.mark.parametrize("h", [0.0, 0.7])
def test_ising_on_qubits(h):
    hi = nk.hilbert.Qubit(2)
    op = nk.operator.IsingJax(hi, nk.graph.Chain(2, pbc=False), h=h, J=-1.3)
    (bond,) = bond_matrices(op)
    np.testing.assert_allclose(bond.reshape(4, 4), op.to_dense(), atol=1e-12)


def test_other_operators_have_no_bond_matrices():
    hi = nk.hilbert.Spin(0.5, 4)
    z = [nk.operator.spin.sigmaz(hi, i) for i in range(4)]
    for op in (z[0] @ z[2], z[0] @ z[1] @ z[2]):
        assert bond_matrices(op.to_jax_operator()) is None
    ring = nk.graph.Chain(4, pbc=True)
    assert bond_matrices(nk.operator.IsingJax(hi, ring, h=1.0)) is None
    assert bond_matrices(z[0].to_pauli_strings()) is None


@pytest.mark.parametrize(
    ("name", "dtype", "log", "n", "chunk"),
    [
        ("ising", float, True, 11, 8),
        ("complex", float, True, 2, None),
        ("complex", complex, True, 11, 8),
        ("ising", complex, False, 2, None),
        ("complex", float, False, 11, 8),
        ("ising", jnp.float32, True, 11, None),
    ],
)
def test_energy_and_grad(monkeypatch, name, dtype, log, n, chunk):
    hi = nk.hilbert.Spin(0.5, n)
    model = MPDOOpen(
        hi,
        bond_dim=3,
        param_dtype=dtype,
        kernel_init=jax.nn.initializers.normal(0.3),
        log_mode=log,
    )
    state = _state(model, log, chunk)
    tol = 1e-4 if dtype == jnp.float32 else 1e-9
    _check(monkeypatch, state, _operator(name, hi), connected._bonds, tol)


def _anisotropic(hi):
    """Terms without any symmetry, on single sites and on pairs that are near and far."""
    sx, sy, sz = (
        [getattr(nk.operator.spin, f"sigma{a}")(hi, i) for i in range(hi.size)]
        for a in "xyz"
    )
    op = nk.operator.LocalOperator(hi, 0.3, dtype=complex)
    op += sum((0.2 + 0.1 * i) * sx[i] - 0.4 * i * sz[i] for i in range(hi.size))
    for i, j in ((0, 1), (1, 3), (7, 2), (0, 8), (4, 5), (5, 8)):
        op += (1 + i) * sx[i] @ sz[j] + sy[i] @ sx[j] - 0.5 * sz[i] @ sz[j]
    return op


COMPLEX = (complex, True, None, False)


@pytest.mark.parametrize(
    ("family", "options", "dtype", "log", "chunk", "ising"),
    [
        (Lines2DSBDO, {}, *COMPLEX),
        (Lines2DSBDO, {"pbc": True}, *COMPLEX),
        (Lifted2DSBDO, {}, *COMPLEX),
        (SnakeSBDO, {}, *COMPLEX),
        (MPDOPeriodic, {}, *COMPLEX),
        (MPDOPeriodic, {"symperiod": 3}, *COMPLEX),
        (MPDOOpen, {}, *COMPLEX),
        (Lines2DSBDO, {"pbc": True}, float, True, 8, True),
        (SnakeSBDO, {}, float, False, 8, False),
        (MPDOPeriodic, {}, float, False, 8, True),
        (Lines2DSBDO, {}, jnp.float32, True, None, True),
    ],
)
def test_products_of_chains(monkeypatch, family, options, dtype, log, chunk, ising):
    hi = nk.hilbert.Spin(0.5, 9)
    model = family(
        hi,
        bond_dim=2,
        kraus_dim=3,
        param_dtype=dtype,
        kernel_init=jax.nn.initializers.normal(0.3),
        log_mode=log,
        **options,
    )
    if ising:
        graph = nk.graph.Square(3, pbc=True)
        op = nk.operator.IsingJax(hi, graph, h=0.7, J=-1.3)
    else:
        op = _anisotropic(hi)
    tol = 1e-4 if dtype == jnp.float32 else 1e-9
    _check(monkeypatch, _state(model, log, chunk), op, connected._chains, tol)


@pytest.mark.parametrize("name", ["mpdo", "ndm"])
def test_diagonal_operator(monkeypatch, name):
    """The density matrix drops out of the estimator, for every model."""
    hi = nk.hilbert.Spin(0.5, 5)
    z = [nk.operator.spin.sigmaz(hi, i) for i in range(5)]
    op = 0.4 * z[1] - z[0] @ z[3] + 0.5 * z[4] @ z[2] + 0.3
    if name == "ndm":
        model = nk.models.NDM(alpha=1, beta=1)
        assert connected.connected_sum(model, op) is None
    else:
        model = MPDOOpen(
            hi,
            bond_dim=3,
            param_dtype=complex,
            kernel_init=jax.nn.initializers.normal(0.3),
            log_mode=True,
        )
    state = _state(model, True, 8, hi)
    _check(monkeypatch, state, op.to_jax_operator(), connected._diagonal, 1e-9)


def test_diagonal_operator_on_a_product_space():
    """Its sites have different sizes, so it is evaluated through its connections."""
    hi = nk.hilbert.Spin(0.5) * nk.hilbert.Fock(2)
    op = nk.operator.LocalOperator(hi, np.diag([1.0, -1.0]), [0])
    assert connected.local_rule(nk.models.NDM(), op) is None


def test_other_operators_use_their_connections():
    hi = nk.hilbert.Spin(0.5, 4)
    x = [nk.operator.spin.sigmax(hi, i) for i in range(4)]
    model = SnakeSBDO(hi, bond_dim=2, log_mode=True)
    three = x[0] @ x[1] @ x[3]
    assert connected.connected_sum(model, three) is None
    assert connected.connected_sum(model, three.to_pauli_strings()) is None
    state = _state(model, True, None)
    s = state.diagonal.samples
    flipped, _ = three.get_conn_padded(s)
    diagonal = state.log_value(jnp.concatenate((s, s), axis=-1))
    pairs = jnp.concatenate((flipped[..., 0, :], s), axis=-1)
    expected = jnp.exp(state.log_value(pairs) - diagonal).mean()
    np.testing.assert_allclose(state.expect(three).mean, expected, rtol=1e-10)
