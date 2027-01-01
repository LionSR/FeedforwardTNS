"""Time a PEPS through full contractions against reused boundary environments."""

import json
from time import perf_counter

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import tyro

import netketx as nkx
from netketx import experiment as x


def _seconds(fn, *args, repeats):
    """Seconds per call after one compiling call, and the last result."""
    out = jax.block_until_ready(fn(*args))
    start = perf_counter()
    for _ in range(repeats):
        out = jax.block_until_ready(fn(*args))
    return (perf_counter() - start) / repeats, out


def main(L: int = 6, D: int = 4, c: int = 2, batch: int = 32, repeats: int = 3):
    """Heisenberg local energies and sweeps of a freshly initialised open L x L PEPS.

    The local energies sum over connected configurations, or contract the terms
    with reused environments. A sweep is L x L Metropolis proposals, each a full
    contraction, or one heat-bath pass over all pairs of neighbours through reused
    environments. Both routes truncate the boundary to ``c * D``, so their energies
    agree up to the truncation error.
    """
    problem = x.Heisenberg(L=L, dim=2)
    hi = problem.hilbert()
    operator = problem.hamiltonian(hi, problem.lattice())
    model = x.PEPS(bond_dim=D, c=c).module(problem, hi)
    samples = hi.random_state(jax.random.key(1), batch)
    variables = model.init(jax.random.key(0), samples)

    @jax.jit
    def by_connected(samples, connected, elements):
        ψ = model.apply(variables, connected) - model.apply(variables, samples)[:, None]
        return jnp.sum(elements * jnp.exp(ψ), axis=-1)

    terms = nkx.operator.NetworkOperator(operator).terms(model)

    @jax.jit
    def by_environments(samples):
        network = model.apply(variables, method=model.network)
        states = hi.states_to_local_indices(samples)
        return network.local_energies(states, terms)

    def sweep_seconds(sampler):
        state = sampler.reset(model, variables, sampler.init_state(model, variables, 0))
        sweeps = lambda: sampler.sample(model, variables, state=state)[0]
        return _seconds(sweeps, repeats=repeats)[0]

    connected, elements = operator.get_conn_padded(samples)
    slow, reference = _seconds(
        by_connected, samples, connected, elements, repeats=repeats
    )
    fast, energies = _seconds(by_environments, samples, repeats=repeats)
    chains = dict(n_chains=batch, dtype=np.int8)
    metropolis = sweep_seconds(nk.sampler.MetropolisLocal(hi, **chains))
    heat_bath = sweep_seconds(nkx.sampler.MetropolisPEPS(hi, exchange=False, **chains))
    record = dict(
        L=L,
        D=D,
        chi=c * D,
        batch=batch,
        dtype=str(energies.dtype),
        device=jax.devices()[0].device_kind,
        connected=connected.shape[1],
        connected_s=slow,
        environments_s=fast,
        speedup=slow / fast,
        max_relative_difference=float(jnp.max(jnp.abs(energies / reference - 1))),
        metropolis_sweep_s=metropolis,
        environments_sweep_s=heat_bath,
        sweep_speedup=metropolis / heat_bath,
    )
    print(json.dumps(record))


tyro.cli(main)
