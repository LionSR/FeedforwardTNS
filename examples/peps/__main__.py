"""Time PEPS local energies: connected configurations against reused environments."""

import json
from time import perf_counter

import jax
import jax.numpy as jnp
import tyro

from netketx import experiment as x
from netketx.models.peps_env import local_energy, patch_terms


def _seconds(fn, *args, repeats):
    """Seconds per call after one compiling call, and the last result."""
    out = jax.block_until_ready(fn(*args))
    start = perf_counter()
    for _ in range(repeats):
        out = jax.block_until_ready(fn(*args))
    return (perf_counter() - start) / repeats, out


def main(L: int = 6, D: int = 4, c: int = 2, batch: int = 32, repeats: int = 3):
    """Heisenberg local energies of a freshly initialised open L x L PEPS.

    Both routes truncate the boundary to ``c * D``, with different schemes, so
    their energies agree only up to the truncation error.
    """
    problem = x.Heisenberg(L=L, dim=2)
    hi = problem.hilbert()
    operator = problem.hamiltonian(hi, problem.lattice())
    model = x.PEPS(bond_dim=D, c=c).module(problem, hi, log=False)
    samples = hi.random_state(jax.random.key(1), batch)
    variables = model.init(jax.random.key(0), samples)

    @jax.jit
    def by_connected(samples, connected, elements):
        ψ = model.apply(variables, connected) / model.apply(variables, samples)[:, None]
        return jnp.sum(elements * ψ, axis=-1)

    tensors = model.apply(variables, method=model.site_tensors)
    terms = patch_terms(operator, L)
    by_environments = jax.jit(
        jax.vmap(lambda qn: local_energy(tensors, qn, c * D, terms))
    )

    connected, elements = operator.get_conn_padded(samples)
    qn = hi.states_to_local_indices(samples).reshape(-1, L, L)
    slow, reference = _seconds(
        by_connected, samples, connected, elements, repeats=repeats
    )
    fast, energies = _seconds(by_environments, qn, repeats=repeats)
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
    )
    print(json.dumps(record))


tyro.cli(main)
