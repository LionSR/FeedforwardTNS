"""The one-pass energy of open MPDO against the sum over connected elements."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

from netketx.models import MPDOOpen
from netketx.operator.bonds import bond_matrices
from netketx.vqs import MCMixedState, MCMixedStateRho
from netketx.vqs.mc_mixed_state import free_energy_grad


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
    state = (MCMixedState if log else MCMixedStateRho)(
        nk.sampler.MetropolisLocal(nk.hilbert.DoubledHilbert(hi), n_chains=4),
        model,
        sampler_diag=nk.sampler.MetropolisLocal(hi, n_chains=4),
        n_samples=16,
        n_samples_diag=32,
        n_discard_per_chain=0,
        chunk_size=chunk,
        seed=3,
    )
    op = _operator(name, hi)
    energy, grad = state.expect_and_grad_operator(op)
    # Gradients of real parameters skip the imaginary part that the force keeps.
    _, force = state.expect_and_forces_operator(op)
    same_part = free_energy_grad.to_grad(force, state.parameters)
    monkeypatch.setattr(free_energy_grad, "bond_matrices", lambda op: None)
    reference, expected = state.expect_and_grad_operator(op)
    tol = 1e-4 if dtype == jnp.float32 else 1e-9
    jax.tree.map(
        lambda x, y: np.testing.assert_allclose(x, y, rtol=tol, atol=tol),
        (energy.mean, energy.variance, grad),
        (reference.mean, reference.variance, expected),
    )
    jax.tree.map(
        lambda x, y: np.testing.assert_allclose(x, y, rtol=tol, atol=tol),
        grad,
        same_part,
    )
    same = jax.tree.map(
        lambda x, y: jnp.asarray(x).dtype == jnp.asarray(y).dtype,
        (energy, grad),
        (reference, expected),
    )
    assert jax.tree.all(same)
