"""Stochastic smoke tests only: no enumeration or diagonalization."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

import netketx as nkx
from netketx.operator.ham_chiral_spin_liquid import plaquette_triangles


@pytest.mark.parametrize("L", [2, 3, 4, 6, 10])
def test_plaquettes(L):
    seen = set()
    for t in plaquette_triangles(L):
        assert min(t) >= 0
        assert max(t) < L**2
        assert frozenset(t) not in seen
        seen.add(frozenset(t))
        (x, y), (a, b), (c, d) = [divmod(i, L) for i in t]
        assert max(x, a, c) - min(x, a, c) == max(y, b, d) - min(y, b, d) == 1
        assert (a - x) * (d - y) - (b - y) * (c - x) == 1
    assert len(seen) == 4 * (L - 1) ** 2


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


def test_ising_mixed_chains():
    g = nk.graph.Square(4, pbc=False)
    hi = nk.hilbert.Spin(0.5, N=g.n_nodes)
    q, p = nkx.sampler.renyi_samplers(hi, g, n_chains=8)
    model = nkx.models.SnakeSBDO(
        hi, bond_dim=2, num_strings=1, log_mode=True, param_dtype=jnp.complex128
    )
    vs = nk.vqs.MCMixedState(
        q, model, sampler_diag=p, n_samples=32, n_samples_diag=32, seed=3
    )
    assert vs.samples.shape[-1] == 2 * hi.size
    assert vs.diagonal.samples.shape[-1] == hi.size
    assert np.isfinite(vs.log_value(vs.samples.reshape(-1, 2 * hi.size))).all()
    assert np.isfinite(
        vs.diagonal.log_value(vs.diagonal.samples.reshape(-1, hi.size))
    ).all()


@pytest.mark.parametrize("kind", ["ising", "csl"])
def test_ground_state_step(kind):
    if kind == "csl":
        H, hi, g = nkx.operator.chiral_spin_liquid(4)
        sampler = nk.sampler.MetropolisExchange(hi, graph=g, n_chains=8)
    else:
        H, hi = nkx.operator.quantum_ising2D(4, J=-1, h=3)
        sampler = nk.sampler.MetropolisLocal(hi, n_chains=8)
    model = nkx.models.SnakeSBS(
        hi, bond_dim=2, num_strings=1, param_dtype=jnp.complex128
    )
    vs = nk.vqs.MCState(sampler, model, n_samples=32, seed=7)
    driver = nk.driver.VMC(
        H, nk.optimizer.Sgd(learning_rate=1e-5), variational_state=vs
    )
    driver.run(n_iter=1, show_progress=False)
    assert np.isfinite(driver.energy.mean)
    if kind == "csl":
        assert np.isfinite(vs.expect(nkx.operator.obs_chiral(4, hi)).mean)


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


@pytest.mark.parametrize("log_mode", [True, False])
def test_legacy_factories_use_global_chain_counts(log_mode):
    from types import SimpleNamespace

    from get_utils import get_sampler_mixed, get_sampler_pure

    graph = nk.graph.Square(3, pbc=False)
    hi = nk.hilbert.Spin(0.5, N=9)
    args = SimpleNamespace(
        log_mode=log_mode,
        n_chains=8,
        n_chains_diag=16,
        n_samples=32,
        n_samples_diag=64,
        exchange_sampler=False,
        custom_sampler=False,
        ham_sampler=False,
        exact_sampler=False,
        localpexchange_sampler=False,
        ham_diagsampler=False,
    )
    pure, _ = get_sampler_pure(hi, graph, args)
    q, p, _ = get_sampler_mixed(hi, nk.hilbert.DoubledHilbert(hi), graph, args)
    assert (pure.n_chains, q.n_chains, p.n_chains) == (8, 8, 16)


@pytest.mark.parametrize("log_mode", [True, False])
def test_legacy_sr_step(log_mode):
    from types import SimpleNamespace

    from get_utils import get_optimizer

    args = SimpleNamespace(
        log_mode=log_mode,
        use_sr=True,
        diag_shift=0.17,
        lr=0.03,
        use_scheduler=False,
        sgd=False,
        niters=1,
        niters_load_from=None,
    )
    _, sr, *_ = get_optimizer(args)
    hi = nk.hilbert.Spin(0.5, N=4)
    sampler = (nk if log_mode else nkx).sampler.MetropolisLocal(hi, n_chains=4)
    state = nk.vqs.MCState if log_mode else nkx.vqs.MCStatePsi

    def apply(variables, x):
        z = variables["params"]["w"] * x[..., 0]
        return z if log_mode else jnp.exp(z)

    v = state(
        sampler,
        apply_fun=apply,
        variables={"params": {"w": jnp.array(0.2)}},
        n_samples=16,
        seed=7,
    )
    expected = 1 / (jnp.var(v.samples[..., 0]) + args.diag_shift)
    np.testing.assert_allclose(sr(v, {"w": jnp.array(1.0)}, 0)["w"], expected)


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


def test_csl_exchange_weights():
    """Compare slot counts against JAX connections, not summed matrix elements."""
    from collections import Counter

    from netketx.operator import chiral_exchange_weights, chiral_spin_liquid

    H, hi, graph = chiral_spin_liquid(4)
    weights = chiral_exchange_weights(4, graph)
    assert Counter(weights.values()) == {3: 12, 5: 12, 2: 18}
    s = hi.random_state(jax.random.key(42), size=10)
    sp, mel = H.get_conn_padded(s)
    for x, rows, coeff in zip(
        np.asarray(s), np.asarray(sp), np.asarray(mel), strict=True
    ):
        counts = Counter(
            tuple(np.flatnonzero(x != y)) for y in rows[coeff != 0] if np.any(x != y)
        )
        assert counts == {(i, j): w for (i, j), w in weights.items() if x[i] != x[j]}


def test_weighted_flip_respects_spin_sector():
    from netketx.sampler import weighted_spin_exchange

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
