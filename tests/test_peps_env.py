"""Amplitudes and local energies from reused boundary environments against full PEPS contractions."""

from itertools import product

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from jax.nn.initializers import normal

from netketx.models import PEPSOpenExact
from netketx.models.peps_env import (
    environments,
    local_energy,
    patch_amplitudes,
    patch_terms,
    select,
)

SAMPLES = 3


def _random_peps(L, D):
    """A PEPS far from the identity initialisation, and its site tensors."""
    hilbert = nk.hilbert.Spin(0.5, L * L)
    model = PEPSOpenExact(hilbert=hilbert, bond_dim=D, kernel_init=normal(0.5))
    samples = hilbert.random_state(jax.random.key(1), SAMPLES)
    variables = model.init(jax.random.key(0), samples)
    tensors = model.apply(variables, method=model.site_tensors)
    qn = hilbert.states_to_local_indices(samples).reshape(-1, L, L)
    return hilbert, model, variables, tensors, samples, qn


def _amplitudes(tensors, qn, chi, patch=(1, 1)):
    def one(q):
        top, bottom = environments(select(tensors, q), chi)
        return patch_amplitudes(tensors, q, top, bottom, patch)

    return jax.vmap(one)(qn)


@pytest.mark.parametrize(
    ("L", "D", "patch"),
    [
        (3, 2, (1, 1)),
        (5, 2, (2, 2)),
        (4, 2, (1, 1)),
        (4, 3, (1, 1)),
        (6, 2, (1, 1)),
        (4, 2, (1, 2)),
        (4, 2, (2, 1)),
        (4, 2, (2, 2)),
        (4, 3, (2, 1)),
    ],
)
def test_patch_amplitudes_match_full_contraction(L, D, patch):
    """Without truncation every configuration of every patch reproduces the exact amplitude."""
    hilbert, model, variables, tensors, samples, qn = _random_peps(L, D)
    amplitudes = _amplitudes(tensors, qn, D ** (L - 1), patch)

    height, width = patch
    local_states = np.asarray(hilbert.local_states)
    grid = np.asarray(samples).reshape(SAMPLES, L, L)
    apply = jax.jit(model.apply)
    for row, column in product(range(L - height + 1), range(L - width + 1)):
        for states in product(range(2), repeat=height * width):
            changed = grid.copy()
            changed[:, row : row + height, column : column + width] = local_states[
                list(states)
            ].reshape(patch)
            exact = apply(variables, jnp.asarray(changed.reshape(SAMPLES, -1)))
            np.testing.assert_allclose(
                amplitudes[(slice(None), row, column, *states)], exact, rtol=1e-8
            )


def test_rows_agree_on_the_unchanged_amplitude():
    """Every row and column gives the same amplitude of the configuration itself."""
    L, D = 4, 2
    _, model, variables, tensors, samples, qn = _random_peps(L, D)
    amplitudes = _amplitudes(tensors, qn, D ** (L - 1))
    unchanged = jnp.take_along_axis(amplitudes, qn[..., None], axis=-1)[..., 0]

    exact = model.apply(variables, samples)
    np.testing.assert_allclose(
        unchanged, jnp.broadcast_to(exact[:, None, None], unchanged.shape), rtol=1e-8
    )


def test_truncated_environments_converge():
    """A boundary bond dimension below the exact one approaches the exact amplitudes."""
    L, D = 6, 2
    _, model, variables, tensors, samples, qn = _random_peps(L, D)
    exact = model.apply(variables, samples)

    def worst_error(chi):
        amplitudes = _amplitudes(tensors, qn, chi)
        unchanged = jnp.take_along_axis(amplitudes, qn[..., None], axis=-1)[..., 0]
        return float(jnp.max(jnp.abs(unchanged / exact[:, None, None] - 1)))

    errors = [worst_error(chi) for chi in (4, 8, 16, 32)]
    assert errors[-1] < 1e-8
    # The order of rounding errors is accidental.
    assert np.all(np.diff(np.maximum(errors, 1e-12)) <= 0)


def _operator(name, hilbert, L):
    graph = nk.graph.Square(L, pbc=False, max_neighbor_order=2)
    spin = nk.operator.spin
    if name == "heisenberg":
        return nk.operator.Heisenberg(hilbert, nk.graph.Square(L, pbc=False))
    if name == "ising":
        return nk.operator.Ising(hilbert, nk.graph.Square(L, pbc=False), h=3.0)
    if name == "j1j2":
        # Diagonal bonds and a constant.
        return nk.operator.Heisenberg(hilbert, graph, J=[1.0, 0.5]) + 2.5
    # Three sites of one plaquette, in an order that is not row-major.
    return sum(
        spin.sigmax(hilbert, i + L + 1)
        @ spin.sigmaz(hilbert, i)
        @ spin.sigmay(hilbert, i + 1)
        for i in (0, 5, 10)
    )


@pytest.mark.parametrize("name", ["heisenberg", "ising", "j1j2", "plaquette"])
def test_local_energy_matches_connected_configurations(name):
    """Contracting the local terms with patch amplitudes equals the sum over connected configurations."""
    L, D = 4, 2
    hilbert, model, variables, tensors, samples, qn = _random_peps(L, D)
    operator = _operator(name, hilbert, L)

    terms = patch_terms(operator, L)
    energies = jax.vmap(lambda q: local_energy(tensors, q, D ** (L - 1), terms))(qn)

    connected, elements = operator.get_conn_padded(samples)
    ratios = (
        model.apply(variables, connected) / model.apply(variables, samples)[:, None]
    )
    np.testing.assert_allclose(energies, jnp.sum(elements * ratios, axis=-1), rtol=1e-8)


def test_patch_terms_reject_sites_beyond_a_plaquette():
    hilbert = nk.hilbert.Spin(0.5, 16)
    distant = nk.operator.spin.sigmaz(hilbert, 0) @ nk.operator.spin.sigmaz(hilbert, 2)
    with pytest.raises(NotImplementedError):
        patch_terms(distant, 4)
    wrapped = nk.operator.spin.sigmaz(hilbert, 3) @ nk.operator.spin.sigmaz(hilbert, 4)
    with pytest.raises(NotImplementedError):
        patch_terms(wrapped, 4)
