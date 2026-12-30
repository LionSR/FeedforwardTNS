"""Samplers and their transition rules."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

import netketx as nkx
from netketx.sampler import weighted_spin_exchange


@pytest.mark.parametrize("kind", ["ising", "csl", "hubbard"])
def test_replica_moves(kind):
    g = nk.graph.Square(4, pbc=False)
    if kind == "hubbard":
        hi = nk.hilbert.SpinOrbitalFermions(
            g.n_nodes, s=0.5, n_fermions_per_spin=(7, 6)
        )
    else:
        hi = nk.hilbert.Spin(0.5, N=g.n_nodes, total_sz=0 if kind == "csl" else None)
    q, p = nkx.sampler.renyi_samplers(hi, g, n_chains=256)
    assert (q.machine_pow, p.machine_pow) == (2, 1)
    z = q.rule.random_state(q, None, None, None, jax.random.key(42))
    np.testing.assert_array_equal(*np.split(z, 2, axis=1))

    def propose(s):
        return q.rule.transition(q, None, None, None, jax.random.key(7), s)[0]

    zp = jax.jit(propose)(z)
    # Replaying the same random permutation must undo it, including on unequal copies.
    np.testing.assert_array_equal(propose(zp), z)
    changed = np.any(np.asarray(zp != z).reshape(256, 2, hi.size), axis=2)
    assert np.any(changed.all(1))
    assert np.any(changed.sum(1) == 1)
    if kind == "hubbard":
        sums = np.asarray(zp).reshape(-1, 2, g.n_nodes).sum(-1)
        assert np.all(sums == (7, 6))
    if kind == "csl":
        assert np.all(np.asarray(zp).reshape(-1, hi.size).sum(-1) == 0)


@pytest.mark.parametrize("power", [1, 2])
def test_raw_sampler_matches_netket(power):
    """Signed amplitudes and their log moduli must yield identical seeded chains."""
    hi = nk.hilbert.Spin(0.5, N=6)
    kw = dict(n_chains=8, machine_pow=power, sweep_size=3)
    raw = nkx.sampler.MetropolisLocal(hi, **kw)
    native = nk.sampler.MetropolisLocal(hi, **kw)

    def amplitude(w, x):
        return x[..., 0] * jnp.exp(w * x.sum(axis=-1))

    def log_abs(w, x):
        return jnp.log(jnp.abs(amplitude(w, x)))

    def draw(sampler, model):
        state = sampler.init_state(model, 0.1, seed=3)
        state = sampler.reset(model, 0.1, state)
        (samples, log_p), state = sampler.sample(
            model, 0.1, state=state, chain_length=8, return_log_probabilities=True
        )
        np.testing.assert_allclose(log_p, sampler.log_pdf(model)(0.1, samples))
        return samples, log_p

    (x, p), (y, q) = draw(raw, amplitude), draw(native, log_abs)
    np.testing.assert_array_equal(x, y)
    np.testing.assert_allclose(p, q)


def test_legacy_replica_keys():
    hi = nk.hilbert.Spin(0.5, N=9)
    sampler = nkx.sampler.MetropolisSampler(
        nk.hilbert.DoubledHilbert(hi), nkx.sampler.rules.CustomLocalRule(), n_chains=64
    )
    with jax.debug_key_reuse(True):
        x = sampler.hilbert.random_state(jax.random.key(12), size=64)
        y, _ = sampler.rule.transition(sampler, None, None, None, jax.random.key(14), x)
    changed = np.asarray(y != x)
    assert set(changed.sum(axis=1)) == {1, 2}
    paired = changed[changed.sum(axis=1) == 2]
    np.testing.assert_array_equal(paired[:, :9], paired[:, 9:])


def test_weighted_flip_respects_spin_sector():
    weights = {(0, 1): 1, (1, 2): 2, (2, 3): 3}
    hi = nk.hilbert.Spin(0.5, N=4, total_sz=0)
    sampler = weighted_spin_exchange(hi, weights, flip_probability=0.25, n_chains=16)
    x = hi.random_state(jax.random.key(42), size=16)
    model = nk.models.RBM()
    variables = model.init(jax.random.key(1), x)
    state = sampler.init_state(model, variables, seed=10)
    y, correction = sampler.rule.transition(
        sampler, model, variables, state, jax.random.key(21), x
    )
    np.testing.assert_array_equal(y.sum(axis=-1), 0)
    flips = np.all(y == -x, axis=-1)
    assert 0 < flips.sum() < 16
    np.testing.assert_array_equal(correction[flips], 0)
    with pytest.raises(ValueError, match="zero-magnetization"):
        weighted_spin_exchange(
            nk.hilbert.Spin(0.5, N=4, total_sz=1), weights, flip_probability=0.25
        )
