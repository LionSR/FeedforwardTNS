"""One fixed-budget complex ground-state run for Glasser et al., Eq. (35)."""

import argparse
from contextlib import redirect_stdout
import json
import sys

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np

from netketx.models import BackflowSBS, GraphFeatures, strings
from netketx.operator import chiral_spin_liquid, obs_chiral

from ..study import summarize


def components(values):
    if not np.iscomplexobj(values):
        raise TypeError("Expected complex local estimators")
    return {"real": summarize(values.real), "imag": summarize(values.imag)}


def run(*, use_graph=False):
    L, seed = 4, 42
    ham, hi, graph = chiral_spin_liquid(L, J=1.0, Jc=1.0, total_sz=0)
    sampler = nk.sampler.MetropolisExchange(hi, graph=graph, d_max=1, n_chains=16)
    encoder = (
        GraphFeatures(tuple(map(tuple, graph.edges())), param_dtype=jnp.complex128)
        if use_graph
        else None
    )
    model = BackflowSBS(
        hi, strings((L, L)), bond_dim=2, encoder=encoder, param_dtype=jnp.complex128
    )
    state = nk.vqs.MCState(
        sampler, model, n_samples=128, n_discard_per_chain=5, seed=seed
    )
    initial = state.parameters
    if any(p.dtype != jnp.complex128 for p in jax.tree.leaves(initial)):
        raise TypeError("Expected only complex128 parameters")
    driver = nk.driver.VMC_SR(
        ham,
        nk.optimizer.Sgd(learning_rate=0.05),
        variational_state=state,
        diag_shift=0.05,
        mode="complex",
        use_ntk=True,
        on_the_fly=False,
        linear_solver=nk.optimizer.solver.cholesky,
    )
    log = nk.logging.RuntimeLog()
    driver.run(n_iter=40, out=log, show_progress=False)
    history = np.asarray(log["Energy"].Mean) / hi.size
    delta = jax.tree.map(lambda p, p0: p - p0, state.parameters, initial)
    leaves = jax.tree.leaves(delta)
    if not np.isfinite(history).all() or not all(np.isfinite(p).all() for p in leaves):
        raise FloatingPointError("Nonfinite CSL training result")
    max_imag_delta = {
        name: max(float(np.abs(p.imag).max()) for p in jax.tree.leaves(group))
        for name, group in delta.items()
    }
    if not all(max_imag_delta.values()):
        raise ValueError(f"Missing imaginary parameter update: {max_imag_delta}")

    probe = nk.vqs.MCState(
        sampler,
        model,
        variables=state.variables,
        n_samples=1024,
        n_discard_per_chain=32,
        seed=seed + 100000,
        sampler_seed=seed + 100000,
    )
    energy = np.asarray(probe.local_estimators(ham).data)
    np.testing.assert_array_equal(np.asarray(probe.samples).sum(axis=-1), 0)
    # obs_chiral sums Pauli triples, four counterclockwise triangles per square.
    chi = np.asarray(probe.local_estimators(obs_chiral(L, hi)).data)
    n_triangles = 4 * (L - 1) ** 2
    result = dict(
        model="csl",
        parameters=state.n_parameters,
        initial_energy=dict(real=float(history[0].real), imag=float(history[0].imag)),
        energy=components(energy / hi.size),
        variance_per_site=float(energy.var() / hi.size),
        chirality_per_triangle=components(chi / (8 * n_triangles)),
        acceptance=float(probe.sampler_state.acceptance),
        rhat=float(nk.stats.statistics(energy.real).R_hat),
    )
    if use_graph:
        result.update(
            encoder="graph", param_dtype="complex128", max_imag_delta=max_imag_delta
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--graph", action="store_true", help="Use complex graph features"
    )
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = run(use_graph=args.graph)
    print(json.dumps(result, allow_nan=False))
