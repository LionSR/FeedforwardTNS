"""Cross three native NetKet kernels on two frozen complex graph-SBS fits."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import sys
from time import perf_counter

from flax.serialization import to_bytes
import jax
import netket as nk
import numpy as np

from netketx.operator import chiral_spin_liquid, obs_chiral
from netketx.operator import chiral_exchange_weights

from .csl import L, components, measure, train, validation_state


def weighted_exchange(hi, graph):
    """Condition the open L×L spin-½ CSL's JAX proposal on a non-self swap.

    For this NN graph, plaquette indexing and J = Jχ = 1, each unlike pair
    has w(i,j) = 1_NN(i,j) + #incident triangles populated slots. Supply
    sorted (n_bonds, 2) clusters and (n_bonds,) float weights. NetKet masks
    equal spins and adds log[M(x)/M(y)] for x → y, with M the eligible
    weight sum (positive throughout the Sz = 0 sector).
    """
    weights = chiral_exchange_weights(L, graph)
    bonds = list(weights)
    return nk.sampler.MetropolisExchange(
        hi,
        clusters=bonds,
        probabilities=[float(weights[edge]) for edge in bonds],
        n_chains=16,
    )


def movement(probe, initial):
    """Return fractions of proposals changing the state, overall and post-discard.

    Replay the native sampler at stride 1 from the same initial state.
    Compare (chain, step, site) spins at retained sweep boundaries to
    verify that the replay counts even moves reversed within a sweep.
    """
    stride = probe.sampler.sweep_size
    steps = (probe.n_discard_per_chain + probe.chain_length) * stride
    one = probe.sampler.replace(sweep_size=1)
    start = one.reset(probe.model, probe.variables, initial)
    (trace, logp), end = one.sample(
        probe.model,
        probe.variables,
        state=start,
        chain_length=steps,
        return_log_probabilities=True,
    )
    if not np.isfinite(start.log_prob).all() or not np.isfinite(logp).all():
        raise FloatingPointError("Nonfinite log weight on validation path")
    np.testing.assert_array_equal(end.n_accepted, probe.sampler_state.n_accepted)
    sweeps = trace[:, stride - 1 :: stride]
    np.testing.assert_array_equal(sweeps[:, probe.n_discard_per_chain :], probe.samples)
    path = np.concatenate((start.σ[:, None], trace), axis=1)
    changed = np.any(path[:, 1:] != path[:, :-1], axis=-1)
    return float(changed.mean()), float(
        changed[:, -probe.chain_length * stride :].mean()
    )


def validate(probe, ham, chiral):
    """Time sampling and complex estimators on (chains, sweeps, L²) ±1 spins.

    At Sz=0 the global inverse stays in-sector. For each retained draw,
    test log[P(-σ)/P(σ)] = 2 Re[log ψ(-σ) − log ψ(σ)] outside the timer.
    """
    initial = jax.block_until_ready(probe.sampler_state)
    start = perf_counter()
    jax.block_until_ready(probe.samples)
    sample_s = perf_counter() - start
    energy, chi = measure(probe, ham, chiral)
    total_s = perf_counter() - start

    move, kept_move = movement(probe, initial)
    # Signed staggered magnetization can expose chains stuck in opposite patterns.
    signs = (-1) ** np.indices((L, L)).sum(axis=0).ravel()
    staggered = np.asarray(probe.samples) @ signs / L**2
    spins = probe.samples.reshape(-1, L**2)
    log_ratio = 2 * (probe.log_value(-spins) - probe.log_value(spins)).real
    abs_log_ratio = np.abs(log_ratio)
    row = dict(
        inversion_median=float(np.median(abs_log_ratio)),
        inversion_max=float(abs_log_ratio.max()),
        acceptance=float(probe.sampler_state.acceptance),
        move=move,
        kept_move=kept_move,
        sample_s=sample_s,
        total_s=total_s,
        staggered_rhat=float(nk.stats.statistics(staggered).R_hat),
    )
    for name, values in (("energy", energy), ("chi", chi)):
        stats = components(values)
        row[name] = stats["real"]["mean"]
        row[name + "_se"] = stats["real"]["se"]
        row[name + "_imag"] = stats["imag"]["mean"]
        row[name + "_imag_se"] = stats["imag"]["se"]
        row[name + "_rhat"] = float(nk.stats.statistics(values.real).R_hat)
    return row


def compare(*, global_flip=False):
    """Keep the original training targets; vary only the fresh-chain probe."""
    ham, hi, graph = chiral_spin_liquid(L, J=1.0, Jc=1.0, total_sz=0)
    chiral = obs_chiral(L, hi)
    training = dict(
        exchange=nk.sampler.MetropolisExchange(hi, graph=graph, d_max=1, n_chains=16),
        hamiltonian=nk.sampler.MetropolisHamiltonian(hi, ham, n_chains=16),
    )
    samplers = dict(training, weighted=weighted_exchange(hi, graph))
    if global_flip:
        # One global proposal per sweep on average. The proposal is an
        # involution in Sz=0, not an assumption that the state is symmetric.
        prob = 1 / hi.size
        weighted = samplers["weighted"]
        rule = nk.sampler.rules.MultipleRules(
            (weighted.rule, nk.sampler.rules.GlobalSpinFlipRule()), (1 - prob, prob)
        )
        samplers = {
            "weighted_flip": nk.sampler.MetropolisSampler(hi, rule, n_chains=16)
        }
    for trained, sampler in training.items():
        state, _ = train(ham, graph, sampler, use_graph=True)
        snapshot = to_bytes(state.variables)
        # Warm each path at full shape, then rotate probe order across seeds.
        order = list(samplers)
        for seed in range(100041, 100046):
            order = order[1:] + order[:1]
            for name in order:
                probe = validation_state(state, samplers[name], seed)
                stats = validate(probe, ham, chiral)
                if (
                    to_bytes(probe.variables) != snapshot
                    or to_bytes(state.variables) != snapshot
                ):
                    raise RuntimeError("Validation changed the trained variables")
                if seed != 100041:
                    yield dict(
                        train=trained,
                        sampler=name,
                        seed=seed,
                        snapshot=sha256(snapshot).hexdigest()[:16],
                        **stats,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--global-flip",
        action="store_true",
        help="Run the additional weighted plus global-flip probe only",
    )
    args = parser.parse_args()
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        for row in compare(global_flip=args.global_flip):
            print(
                json.dumps(row, allow_nan=False, separators=(",", ":")),
                file=output,
                flush=True,
            )
