"""Small regression checks for NetKet main and current JAX public APIs."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

from netketx import jax as raw
from netketx.operator.ham_long_range import long_range_Rydberg1D
from netketx.optimizer.qgt.qgt_jacobian_dense import convert_tree_to_dense_format


def test_jit_can_return_log_pullbacks():
    def amplitude(w, x):
        return 1.0 + (1 + 0.1j) * w * x

    @jax.jit
    def linearize(w, x):
        _, direct = raw.vjp(lambda a: amplitude(a, x), w)
        batched = raw.vjp_chunked(
            amplitude,
            w,
            x,
            chunk_size=4,
            chunk_argnums=1,
            nondiff_argnums=1,
            return_forward=True,
        )
        return direct, batched

    x = jnp.arange(10.0)
    w = jnp.array(0.25)
    direct, batched = linearize(w, x)
    y, (g,) = batched(jnp.ones_like(x))
    np.testing.assert_allclose(y, amplitude(w, x))
    np.testing.assert_allclose(g, direct(jnp.ones_like(x))[0], atol=1e-12)


def test_tree_roundtrip():
    tree = {"x": jnp.array([2.0, -3.0]), "b": jnp.array(1.0)}
    flat, restore = convert_tree_to_dense_format(tree, "real")
    for key, value in restore(flat).items():
        np.testing.assert_array_equal(value, tree[key])


def test_sampler_keeps_chunk_size():
    sampler = nk.sampler.MetropolisLocal(
        nk.hilbert.Spin(0.5, N=4), n_chains=16, chunk_size=4
    )
    assert sampler.chunk_size == 4


@pytest.mark.parametrize("periodic", [False, True])
def test_rydberg_endpoints(periodic):
    # Only the endpoints are occupied. Their separation is 3 (open) or 1 (ring).
    h, _ = long_range_Rydberg1D(4, Omega=0.5, Delta=0.2, alpha=2, pbc=periodic)
    x = jnp.array([[1, -1, -1, 1]], dtype=jnp.int8)
    y, matrix = h.get_conn_padded(x)
    same = jnp.all(y == x[:, None], axis=-1)
    np.testing.assert_allclose(
        jnp.sum(matrix * same), -0.4 + (1 if periodic else 1 / 9)
    )
    np.testing.assert_allclose(jnp.sum(matrix * ~same), 4 * 0.5)


def test_even_ground_state_projection():
    from examples.spin_sbs import make_driver

    state = make_driver(
        L=2,
        pattern="lines",
        encoder="bare",
        bond_dim=2,
        beta_r=None,
        chains=8,
        samples=32,
        seed=3,
        lr=1e-4,
    ).state
    even = nk.symmetry.spin_flip_representation(state.hilbert).project(
        state, label="+1"
    )
    samples = state.hilbert.random_state(jax.random.key(42), size=8)
    np.testing.assert_allclose(
        jnp.exp(even.log_value(samples)), jnp.exp(even.log_value(-samples)), atol=1e-12
    )
