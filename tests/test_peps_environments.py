"""Amplitudes from reused boundary environments against full PEPS contractions."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from jax.nn.initializers import normal

from netketx.models import PEPSOpenExact
from netketx.models.peps_env import single_site_amplitudes


def _random_peps(L, D):
    """A PEPS far from the identity initialisation, and its site tensors."""
    hilbert = nk.hilbert.Spin(0.5, L * L)
    model = PEPSOpenExact(hilbert=hilbert, bond_dim=D, kernel_init=normal(0.5))
    samples = hilbert.random_state(jax.random.key(1), 3)
    variables = model.init(jax.random.key(0), samples)
    tensors = model.apply(variables, method=model.site_tensors)
    qn = hilbert.states_to_local_indices(samples).reshape(-1, L, L)
    return hilbert, model, variables, tensors, samples, qn


@pytest.mark.parametrize("L,D", [(4, 2), (4, 3), (6, 2)])
def test_single_site_amplitudes_match_full_contraction(L, D):
    """Without truncation every changed site reproduces the exact amplitude."""
    hilbert, model, variables, tensors, samples, qn = _random_peps(L, D)
    chi = D ** (L - 1)
    amplitudes = jax.vmap(lambda q: single_site_amplitudes(tensors, q, chi))(qn)

    # Each configuration with one site set to each local state, in (row, column, state) order.
    local_states = jnp.asarray(hilbert.local_states, samples.dtype)
    changed = jnp.broadcast_to(samples[:, None, None, :], (3, L * L, 2, L * L))
    changed = changed.at[:, jnp.arange(L * L), :, jnp.arange(L * L)].set(local_states)
    exact = model.apply(variables, changed).reshape(3, L, L, 2)

    assert np.abs(exact).min() > 0
    np.testing.assert_allclose(amplitudes, exact, rtol=1e-8)


def test_rows_agree_on_the_unchanged_amplitude():
    """Every row and column gives the same amplitude of the configuration itself."""
    L, D = 4, 2
    _, model, variables, tensors, samples, qn = _random_peps(L, D)
    amplitudes = jax.vmap(lambda q: single_site_amplitudes(tensors, q, D ** (L - 1)))(qn)
    unchanged = jnp.take_along_axis(amplitudes, qn[..., None], axis=-1)[..., 0]

    exact = model.apply(variables, samples)
    np.testing.assert_allclose(unchanged, jnp.broadcast_to(exact[:, None, None], unchanged.shape), rtol=1e-8)


def test_truncated_environments_converge():
    """A boundary bond dimension below the exact one approaches the exact amplitudes."""
    L, D = 6, 2
    _, model, variables, tensors, samples, qn = _random_peps(L, D)
    exact = model.apply(variables, samples)

    def worst_error(chi):
        amplitudes = jax.vmap(lambda q: single_site_amplitudes(tensors, q, chi))(qn)
        unchanged = jnp.take_along_axis(amplitudes, qn[..., None], axis=-1)[..., 0]
        return float(jnp.max(jnp.abs(unchanged / exact[:, None, None] - 1)))

    errors = [worst_error(chi) for chi in (4, 8, 16, 32)]
    assert errors[-1] < 1e-8
    assert errors == sorted(errors, reverse=True)
