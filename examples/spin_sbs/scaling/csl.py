"""One fixed-budget complex ground-state run for Glasser et al., Eq. (35)."""

import argparse
import json
import sys
from contextlib import redirect_stdout

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np

from netketx.models import BackflowSBS, GraphFeatures, strings
from netketx.operator import chiral_spin_liquid, obs_chiral

L = 4


def problem():
    """Return the open 4×4 Glasser Hamiltonian at J = Jχ = 1, its graph and chirality."""
    ham, hi, graph = chiral_spin_liquid(L, J=1.0, Jc=1.0, total_sz=0)
    return ham, graph, obs_chiral(L, hi)


def training_samplers(ham, graph):
    """Native NetKet kernels on 16 chains, named as the fits they train."""
    hi = ham.hilbert
    return dict(
        exchange=nk.sampler.MetropolisExchange(hi, graph=graph, d_max=1, n_chains=16),
        hamiltonian=nk.sampler.MetropolisHamiltonian(hi, ham, n_chains=16),
    )


def summarize(values):
    """Mean, and its standard error from the means of independent chains."""
    chains = np.asarray(values, dtype=float)
    if chains.ndim != 2 or min(chains.shape) < 2 or not np.isfinite(chains).all():
        raise ValueError("Need finite measurements on multiple chains and steps.")
    means = chains.mean(axis=1)
    return dict(
        mean=float(means.mean()), se=float(means.std(ddof=1) / np.sqrt(len(means)))
    )


def components(values):
    if not np.iscomplexobj(values):
        raise TypeError("Expected complex local estimators")
    return {"real": summarize(values.real), "imag": summarize(values.imag)}


def train(ham, graph, sampler, *, use_graph=False):
    """Return the post-update state and training diagnostics, without validating."""
    hi = ham.hilbert
    encoder = (
        GraphFeatures(tuple(map(tuple, graph.edges())), param_dtype=jnp.complex128)
        if use_graph
        else None
    )
    model = BackflowSBS(
        hi, strings((L, L)), bond_dim=2, encoder=encoder, param_dtype=jnp.complex128
    )
    state = nk.vqs.MCState(
        sampler, model, n_samples=128, n_discard_per_chain=5, seed=42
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

    report = dict(
        model="csl",
        parameters=state.n_parameters,
        initial_energy=dict(real=float(history[0].real), imag=float(history[0].imag)),
    )
    if use_graph:
        report.update(
            encoder="graph", param_dtype="complex128", max_imag_delta=max_imag_delta
        )
    return state, report


def validation_state(state, sampler, seed):
    """Start fresh chains at exactly the trained variables."""
    return nk.vqs.MCState(
        sampler,
        state.model,
        variables=state.variables,
        n_samples=1024,
        n_discard_per_chain=32,
        seed=seed,
        sampler_seed=seed,
    )


def measure(probe, ham, chiral):
    """Complex energy per site and spin chirality per triangle on the same draws."""
    energy = np.asarray(probe.local_estimators(ham).data)
    chi = np.asarray(probe.local_estimators(chiral).data)
    np.testing.assert_array_equal(np.asarray(probe.samples).sum(axis=-1), 0)
    # obs_chiral sums Pauli triples, four counterclockwise triangles per square.
    return energy / ham.hilbert.size, chi / (8 * 4 * (L - 1) ** 2)


def run(*, use_graph=False):
    ham, graph, chiral = problem()
    sampler = training_samplers(ham, graph)["exchange"]
    state, result = train(ham, graph, sampler, use_graph=use_graph)
    probe = validation_state(state, sampler, 100042)
    energy, chi = measure(probe, ham, chiral)
    result.update(
        energy=components(energy),
        variance_per_site=float(energy.var() * ham.hilbert.size),
        chirality_per_triangle=components(chi),
        acceptance=float(probe.sampler_state.acceptance),
        rhat=float(nk.stats.statistics(energy.real).R_hat),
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
