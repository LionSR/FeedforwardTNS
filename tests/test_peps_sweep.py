"""Sweeps and local estimators of a PEPS through NetKet, against exact sums."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from jax.nn.initializers import normal

from netketx import experiment as x
from netketx.experiment import replace
from netketx.models import PEPSOpenExact
from netketx.sampler import SweepSampler
from netketx.vqs import MCStatePEPS


def _state(L, total_sz=None, *, chains, samples):
    """An exactly contracted PEPS far from its initialisation, sampled by sweeps."""
    hilbert = nk.hilbert.Spin(0.5, L * L, total_sz=total_sz)
    model = PEPSOpenExact(
        hilbert=hilbert, bond_dim=2, kernel_init=normal(0.5), log_mode=True
    )
    sampler = SweepSampler(hilbert, n_chains=chains, dtype=np.int8)
    return MCStatePEPS(sampler, model, n_samples=samples, n_discard_per_chain=4, seed=0)


def _exact(state):
    return nk.vqs.FullSumState(state.hilbert, state.model, variables=state.variables)


@pytest.mark.parametrize("total_sz", [None, 0])
def test_sweeps_sample_the_born_distribution(total_sz):
    """Single sites, or neighbours at fixed magnetisation, reach the exact frequencies."""
    samples = 1024 * 32
    state = _state(2, total_sz, chains=1024, samples=samples)
    hilbert = state.hilbert
    probability = np.abs(np.asarray(_exact(state).to_array())) ** 2

    numbers = hilbert.states_to_numbers(state.samples.reshape(-1, hilbert.size))
    frequency = np.bincount(np.asarray(numbers), minlength=hilbert.n_states) / samples
    error = np.sqrt(probability * (1 - probability) / samples)
    assert np.max(np.abs(frequency - probability)) < 5 * np.max(error)


def test_swept_energy_matches_the_exact_one():
    state = _state(4, 0, chains=64, samples=4096)
    hamiltonian = nk.operator.Heisenberg(state.hilbert, nk.graph.Square(4, pbc=False))
    assert np.all(np.sum(np.asarray(state.samples), axis=-1) == 0)

    energy = state.expect(hamiltonian)
    exact = _exact(state).expect(hamiltonian)
    assert abs(energy.mean - exact.mean) < 4 * energy.error_of_mean


def test_log_probabilities_are_those_of_the_model():
    state = _state(2, chains=8, samples=8)
    (samples, log_probabilities), _ = state.sampler.sample(
        state.model,
        state.variables,
        state=state.sampler_state,
        chain_length=3,
        return_log_probabilities=True,
    )
    amplitudes = state.model.apply(state.variables, samples)
    np.testing.assert_allclose(log_probabilities, 2 * amplitudes.real)


def _operators(hilbert, L):
    graph = nk.graph.Square(L, pbc=False, max_neighbor_order=2)
    magnetisation = sum(nk.operator.spin.sigmaz(hilbert, i) for i in range(L * L))
    return {
        "neighbours": nk.operator.Heisenberg(hilbert, nk.graph.Square(L, pbc=False)),
        "converted": nk.operator.Ising(hilbert, nk.graph.Square(L, pbc=False), h=3.0),
        "plaquettes": nk.operator.Heisenberg(hilbert, graph, J=[1.0, 0.5]) + 2.5,
        # No plaquette holds every pair of sites: connected configurations.
        "distant": magnetisation @ magnetisation,
        "constant": nk.operator.LocalOperator(hilbert, constant=1.5),
    }


def _connected(state, operator):
    """Local estimators of the samples from their connected configurations."""
    samples = state.samples.reshape(-1, state.hilbert.size)
    connected, elements = operator.get_conn_padded(samples)
    apply = jax.jit(state.model.apply)
    ratios = jnp.exp(
        apply(state.variables, connected) - apply(state.variables, samples)[:, None]
    )
    return jnp.sum(elements * ratios, axis=-1)


@pytest.mark.parametrize(
    "name", ["neighbours", "converted", "plaquettes", "distant", "constant"]
)
@pytest.mark.parametrize("chunk_size", [None, 8])
def test_local_estimators_match_connected_configurations(name, chunk_size):
    state = _state(4, chains=4, samples=16)
    state.chunk_size = chunk_size
    operator = _operators(state.hilbert, 4)[name].to_jax_operator()
    estimators = state.local_estimators(operator).data
    np.testing.assert_allclose(
        estimators.reshape(-1), _connected(state, operator), rtol=1e-8
    )


def test_environments_of_an_exact_peps_are_exact():
    """On 5 x 5 a truncation meets blocks of higher rank than the boundary it builds."""
    state = _state(5, chains=4, samples=8)
    operator = _operators(state.hilbert, 5)["neighbours"].to_jax_operator()
    estimators = state.local_estimators(operator).data
    np.testing.assert_allclose(
        estimators.reshape(-1), _connected(state, operator), rtol=1e-8
    )


def test_sweep_rule_trains_resumes_and_evaluates(tmp_path):
    e = x.Experiment(
        problem=x.Heisenberg(L=4, dim=2, total_sz=0.0),
        ansatz=x.PEPS(bond_dim=2),
        sampling=x.Sampling(rule="sweep", chains=4, samples=32),
        steps=1,
    )
    assert x.train(e, root=tmp_path).step == 1
    run = x.train(replace(e, steps=2), root=tmp_path)
    assert run.step == 2
    params = run.variables()["params"]
    assert all(np.isfinite(p).all() for p in jax.tree.leaves(params))

    values = x.evaluate(run, samples=64)["values"]
    assert np.isfinite(values["Energy"]["Mean"])
    assert values["mz"]["Mean"] == 0


@pytest.mark.parametrize(
    "changes",
    [dict(ansatz=x.MPS(bond_dim=2)), dict(ansatz=x.PEPS(), amplitudes="raw")],
)
def test_sweep_rule_needs_a_peps_with_log_amplitudes(changes):
    with pytest.raises(ValueError, match="sweep"):
        x.Experiment(sampling=x.Sampling(rule="sweep"), **changes)
