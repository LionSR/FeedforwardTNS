"""Rényi entropies of any order: exact traces of small kernels, forces and moves."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from flax import serialization
from jax.flatten_util import ravel_pytree

import netketx as nkx
from netketx.sampler import FlipRule, ReplicaRule, renyi_samplers


def spins():
    graph = nk.graph.Chain(3, pbc=False)
    return graph, nk.hilbert.Spin(0.5, 3), None


def electrons():
    graph = nk.graph.Chain(2, pbc=False)
    hi = nk.hilbert.SpinOrbitalFermions(2, s=0.5, n_fermions_per_spin=(1, 1))
    return graph, hi, None


def spin_one():
    graph = nk.graph.Chain(2, pbc=False)
    return graph, nk.hilbert.Spin(1, 2), None


def fermion_hops():
    graph, hi, _ = electrons()
    return graph, hi, nk.sampler.rules.FermionHopRule(hi, graph=graph)


class Gram:
    """log ρ̃(s, s') = log Σₐ v(s, a) v(s', a)* with a free complex factor v."""

    def __init__(self, hilbert, rank=3):
        self.hilbert, self.rank = hilbert, rank

    def init(self, rngs, x, **kwargs):
        key = rngs["params"] if isinstance(rngs, dict) else rngs
        shape = (2, self.hilbert.n_states, self.rank)
        return {"params": {"v": jax.random.normal(key, shape, float)}}

    def factor(self, params):
        return params["v"][0] + 1j * params["v"][1]

    def apply(self, variables, x, **kwargs):
        s, t = jnp.split(x, 2, axis=-1)
        v = self.factor(variables["params"])
        i, j = map(self.hilbert.states_to_numbers, (s, t))
        return jnp.log((v[i] * v[j].conj()).sum(-1))


def mixed(system, order, *, samples=64, chains=12, seed=3, model=None):
    graph, hi, rule = system()
    q, p = renyi_samplers(hi, graph, order=order, rule=rule, n_chains=chains)
    pair, _ = renyi_samplers(hi, graph, rule=rule, n_chains=chains)
    extra = {} if order == 2 else dict(order=order, sampler_cycle=q)
    model = model or Gram(hi)
    return nkx.vqs.MCMixedState(
        pair, model, sampler_diag=p, n_samples=samples, n_samples_diag=samples,
        n_discard_per_chain=50, seed=seed, **extra,
    )  # fmt: skip


def density(state):
    v = np.asarray(state.model.factor(state.parameters))
    rho = v @ v.conj().T
    return rho / np.trace(rho).real


@pytest.mark.parametrize("system", [spins, electrons, spin_one, fermion_hops])
@pytest.mark.parametrize("order", [2, 3, 4])
def test_sampled_cycles_and_entropy(system, order):
    v = mixed(system, order, samples=12 * 2048)
    rho = density(v)
    trace = np.trace(np.linalg.matrix_power(rho, order)).real
    s, tr = v.entropy()
    assert abs(tr.mean - trace) < 5 * tr.error_of_mean + 1e-12
    assert abs(s.mean - np.log(trace) / (1 - order)) < 5 * s.error_of_mean + 1e-12
    purity = v.purity()
    exact = np.trace(rho @ rho).real
    assert abs(purity.mean - exact) < 5 * purity.error_of_mean + 1e-12

    # Marginal of the first replica under the replica sampler, against its exact law.
    draws = np.asarray(v.samples if order == 2 else v.cycle.samples)
    n = v.hilbert_physical.size
    first = v.hilbert_physical.states_to_numbers(draws[..., :n])
    d = len(rho)
    frequency = np.stack([np.bincount(c, minlength=d) / c.size for c in first])
    weight = np.abs(rho)
    exact = np.diag(np.linalg.matrix_power(weight, order))
    error = frequency.std(0, ddof=1) / np.sqrt(len(frequency))
    np.testing.assert_array_less(
        abs(frequency.mean(0) - exact / exact.sum()), 6 * error + 2e-3
    )


@pytest.mark.parametrize("order", [2, 3, 4])
@pytest.mark.parametrize("chunk", [None, 8])
def test_force_matches_frozen_sample_reweighting(order, chunk):
    v = mixed(spins, order)
    v.chunk_size_grad = chunk
    graph, hi, _ = spins()
    h = nk.operator.Ising(hi, graph, h=0.7).to_jax_operator()
    params, unpack = ravel_pytree(v.parameters)
    p = v.diagonal.samples.reshape(-1, 3)
    q = v.samples if order == 2 else v.cycle.samples
    q = q.reshape(len(q) * q.shape[1], order, 3)
    t, elements = h.get_conn_padded(p)
    s = jnp.broadcast_to(p[:, None], t.shape)

    def rho(w, x, y):
        return jnp.exp(
            v.model.apply({"params": unpack(w)}, jnp.concatenate((x, y), -1))
        )

    def cycle(w):
        return jnp.prod(rho(w, q, jnp.roll(q, -1, axis=1)), axis=1)

    p0, q0 = rho(params, p, p).real, cycle(params)

    def objective(w, beta):
        z = (rho(w, p, p).real / p0).mean()
        e = ((elements * rho(w, t, s)).sum(-1) / p0).real.mean() / z
        trace = (cycle(w) / abs(q0)).real.mean() / z**order
        return beta * e + jnp.log(trace) / (order - 1)

    for beta in (0.0, 0.4):
        _, grad = nkx.vqs.energy_and_grad(v, nkx.observable.FreeEnergy(h, beta))
        np.testing.assert_allclose(
            ravel_pytree(grad)[0], jax.grad(objective)(params, beta), atol=1e-10
        )


class Modulus(Gram):
    """log |ρ̃(s, s')| of the Gram kernel, returned as a real or a complex number."""

    dtype = float

    def apply(self, variables, x, *, mutable=False, **kwargs):
        values = super().apply(variables, x).real.astype(self.dtype)
        return values if mutable is False else (values, {})


@pytest.mark.parametrize("mutable", [False, "cache"])
def test_cycle_force_of_a_real_kernel(mutable):
    graph, hi, _ = spins()
    h = nk.operator.Ising(hi, graph, h=0.7).to_jax_operator()
    gradients = []
    for dtype in (float, complex):
        model = Modulus(hi)
        model.dtype = dtype
        v = mixed(spins, 3, model=model)
        v.chunk_size_grad = 8
        observable = nkx.observable.FreeEnergy(h, 0.4)
        _, grad = nkx.vqs.energy_and_grad(v, observable, mutable=mutable)
        gradients.append(ravel_pytree(grad)[0])
    assert np.linalg.norm(gradients[0]) > 1e-3
    np.testing.assert_allclose(*gradients, atol=1e-12)


def test_only_declared_involutions_are_shared():
    hop = fermion_hops()[2]
    assert ReplicaRule(hop).shared is None
    with pytest.raises(TypeError, match="involution"):
        ReplicaRule(hop, shared=hop)
    assert isinstance(
        ReplicaRule(nk.sampler.rules.LocalRule(), replicas=3).shared, FlipRule
    )


def test_graph_must_match_the_hilbert_space():
    with pytest.raises(ValueError, match="nodes"):
        renyi_samplers(nk.hilbert.Spin(0.5, 3), nk.graph.Chain(4), order=3)


def test_parameter_updates_reach_the_cycles():
    v = mixed(spins, 3)
    before = np.asarray(v.cycle.samples)
    v.parameters = jax.tree.map(lambda x: 2 * x + 1, v.parameters)
    after = np.asarray(v.cycle.samples)
    assert not np.array_equal(before, after)
    np.testing.assert_array_equal(after, v.cycle.samples)
    jax.tree.map(np.testing.assert_array_equal, v.cycle.parameters, v.parameters)
    v.reset()
    assert not np.array_equal(after, v.cycle.samples)


def test_checkpoint_restores_the_cycles():
    v, w = mixed(spins, 3), mixed(spins, 3, seed=4)
    v.sample()
    draws = np.asarray(v.cycle.samples)
    w = serialization.from_state_dict(w, serialization.to_state_dict(v))
    v.reset()
    w.reset()
    np.testing.assert_array_equal(v.cycle.samples, w.cycle.samples)
    assert not np.array_equal(draws, w.cycle.samples)
    # Restoring from a template leaves the samples of the template alone.
    before = np.asarray(v.cycle.samples)
    serialization.from_state_dict(v, serialization.to_state_dict(w))
    assert v.cycle._samples is not None
    np.testing.assert_array_equal(before, v.cycle.samples)


def test_shared_moves_connect_all_local_states():
    """A diagonal density matrix of spins 1 can only be sampled by shared moves."""
    graph, hi, _ = spin_one()
    q, _ = renyi_samplers(hi, graph, order=3, n_chains=8)

    class Diagonal:
        def init(self, rngs, x, **kwargs):
            return {"params": {}}

        def apply(self, variables, x, **kwargs):
            replicas = x.reshape(*x.shape[:-1], 3, 2)
            equal = (replicas == replicas[..., :1, :]).all((-1, -2))
            return jnp.where(equal, 0.0, -jnp.inf)

    v = nk.vqs.MCState(q, Diagonal(), n_samples=8 * 512, seed=1)
    seen = hi.states_to_numbers(np.asarray(v.samples)[..., :2])
    counts = np.stack([np.bincount(c, minlength=9) / c.size for c in seen])
    np.testing.assert_allclose(counts.mean(0), 1 / 9, atol=0.02)
    assert (counts > 0).all()


def test_exchanges_are_refused_where_they_are_not_ergodic():
    with pytest.raises(ValueError, match="more than two local states"):
        renyi_samplers(nk.hilbert.Spin(1, 2, total_sz=0), nk.graph.Chain(2))


@pytest.mark.parametrize("order", [2, 3])
def test_mixed_rules_on_a_product_space(order):
    """`MultipleRules` keeps a rule state, and NetKet flattens the product of the replicas."""
    hi = nk.hilbert.Spin(0.5, 1) * nk.hilbert.Fock(2, 1)
    local = nk.sampler.rules.TensorRule(hi, [nk.sampler.rules.LocalRule()] * 2)
    rule = nk.sampler.rules.MultipleRules((local, local), [0.4, 0.6])
    v = mixed(lambda: (None, hi, rule), order, samples=12 * 2048)
    trace = np.trace(np.linalg.matrix_power(density(v), order)).real
    _, ratio = v.entropy()
    assert abs(ratio.mean - trace) < 5 * ratio.error_of_mean + 1e-12
    draws = v.samples if order == 2 else v.cycle.samples
    assert draws.shape[-1] == order * hi.size


def test_default_chains_and_warmup_of_the_cycles():
    v = mixed(spins, 3, chains=16)
    v.entropy()
    assert v.cycle.n_discard_per_chain == 50
    v.n_discard_per_chain = 70
    assert v.cycle.n_discard_per_chain == 70
