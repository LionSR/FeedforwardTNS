"""The energy of a PEPDO from its environments, against explicit sums over the connected elements."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from jax.nn.initializers import normal

from netketx.models import PEPDOOpen
from netketx.observable import FreeEnergy
from netketx.operator import chiral_spin_liquid
from netketx.peps.kernels import two_layers
from netketx.sampler import renyi_samplers
from netketx.vqs import MCMixedState, energy_and_grad
from netketx.vqs.mc_mixed_state import connected, expect, free_energy_grad

L = 3


def _system(dtype, field=0.7):
    """A Heisenberg model in a transverse field, and a PEPDO whose contraction is not truncated."""
    hilbert = nk.hilbert.Spin(0.5, L * L)
    graph = nk.graph.Grid([L, L], pbc=False)
    operator = nk.operator.Heisenberg(hilbert, graph, sign_rule=True)
    operator += field * sum(nk.operator.spin.sigmax(hilbert, i) for i in range(L * L))
    options = dict(kernel_init=normal(0.4), param_dtype=dtype, log_mode=True)
    return hilbert, graph, operator, PEPDOOpen(hilbert, 2, 2, c=4, **options)


@pytest.mark.parametrize(
    ("dtype", "chiral"),
    [(jnp.float64, False), (jnp.complex128, False), (jnp.complex128, True)],
)
def test_energy_and_derivative(dtype, chiral, monkeypatch):
    """The terms on pairs, and those on three sites of a plaquette, which need the pairs on its diagonals."""
    # Without truncation the derivative is exact up to the damping of small singular values. With 1e-4 some
    # random vectors of the sketch give an error above the tolerance.
    monkeypatch.setattr(two_layers, "CUT", 1e-5)
    hilbert, _, operator, model = _system(dtype)
    if chiral:
        operator = chiral_spin_liquid(L, total_sz=None)[0]
    s = hilbert.random_state(jax.random.key(2), 3)
    variables = model.init(jax.random.key(1), jnp.concatenate([s, s], -1))
    flat, unravel = ravel_pytree(variables)
    t, elements = operator.get_conn_padded(s)
    columns = jnp.broadcast_to(s[:, None], t.shape)
    kernel, args = connected.connected_sum(model, operator)

    def log_rho(w, rows, cols):
        return model.apply(unravel(w), jnp.concatenate([rows, cols], -1))

    def explicit(w):
        ratio = jnp.exp(log_rho(w, t, columns) - log_rho(w, s, s)[:, None])
        return jnp.sum(elements * ratio, axis=1)

    def found(w):
        return kernel(unravel(w), s, args)

    def gradient(f):
        return jax.grad(lambda w: jnp.sum(f(w).real))(flat)

    np.testing.assert_allclose(found(flat), explicit(flat), rtol=1e-10)
    np.testing.assert_allclose(gradient(found), gradient(explicit), atol=1e-4)


def test_mixed_state_uses_the_environments(monkeypatch):
    monkeypatch.setattr(two_layers, "CUT", 1e-5)
    hilbert, graph, operator, model = _system(float)
    q, p = renyi_samplers(hilbert, graph, n_chains=4)
    state = MCMixedState(q, model, sampler_diag=p, n_samples=16, seed=1, chunk_size=8)
    energy = state.expect(operator)
    stats, gradient = energy_and_grad(state, FreeEnergy(operator, 0.5))
    np.testing.assert_allclose(stats.mean, energy.mean, rtol=1e-10)
    for module in (expect, free_energy_grad):
        monkeypatch.setattr(module, "local_rule", lambda model, operator: None)
    np.testing.assert_allclose(state.expect(operator).mean, energy.mean, rtol=1e-10)
    _, explicit = energy_and_grad(state, FreeEnergy(operator, 0.5))
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-4), gradient, explicit
    )


def test_other_operators_use_the_explicit_elements():
    hilbert, _, _, model = _system(float)
    corners = nk.operator.spin.sigmaz(hilbert, 0) @ nk.operator.spin.sigmaz(hilbert, 8)
    assert connected.connected_sum(model, corners) is None


def test_basis_of_nearly_lower_rank():
    """The derivative of the space of a sketch stays bounded where its inverse singular values do not."""
    keys = jax.random.split(jax.random.key(0), 4)
    left, right, change = (
        jax.random.normal(k, (n, 6)) for k, n in zip(keys, (40, 6, 40))
    )
    left, right = jnp.linalg.qr(left)[0], jnp.linalg.qr(right)[0]

    def projection(sizes, dtype):
        sketch = ((left * sizes) @ right.T).astype(dtype)

        def project(Y):
            Q = two_layers.orthonormal(Y)
            return Q @ Q.T

        return jax.jvp(project, (sketch,), (change.astype(dtype),))[1]

    # All singular values are large: compare with the exact change of the projection.
    sizes = jnp.array([1, 0.9, 0.8, 0.7, 0.6, 0.5])
    half = (change - left @ (left.T @ change)) @ right @ (left / sizes).T
    np.testing.assert_allclose(projection(sizes, float), half + half.T, atol=1e-4)
    # One of them is lost in single precision.
    small = projection(sizes.at[-1].set(1e-8), jnp.float32)
    assert jnp.linalg.norm(small) < 10 / two_layers.CUT
