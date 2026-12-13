"""Long-chain validation of native samplers on the two frozen 4×4 graph fits."""

from contextlib import redirect_stdout
from hashlib import sha256
import json
import sys
from time import perf_counter

from flax.serialization import to_bytes
import jax
import netket as nk
import numpy as np

from netketx.operator import chiral_exchange_weights, chiral_spin_liquid, obs_chiral
from netketx.sampler import weighted_spin_exchange

from ..study import summarize
from .csl import L, measure, train, validation_state

CHECKERBOARD = (-1) ** np.indices((L, L)).sum(axis=0).ravel()
CHUNK = 1024
SEEDS = range(100042, 100046)


def observables(probe, energy, chi):
    """Reduce one block to real (chain, sweep) time series, preserving order."""
    spins = np.asarray(probe.samples)
    m = spins @ CHECKERBOARD / L**2
    grid = spins.reshape(*m.shape, L, L)
    nn = (grid[..., 1:, :] * grid[..., :-1, :]).mean(axis=(-2, -1))
    nn += (grid[..., 1:] * grid[..., :-1]).mean(axis=(-2, -1))
    far = spins[..., 0] * spins[..., -1] + spins[..., L - 1] * spins[..., -L]

    # Conditional mean of m on {s, -s}; no assumption of equal probability.
    s = probe.samples.reshape(-1, L**2)
    d = np.asarray((probe.log_value(s) - probe.log_value(-s)).real)
    if not np.isfinite(d).all():
        raise FloatingPointError("Nonfinite inversion log ratio")
    return dict(
        m=m,
        abs_m=np.abs(m),
        m2=m**2,
        nn=nn / 2,
        far=far / 2,
        residual=m * (1 - np.tanh(d.reshape(m.shape))),
        energy=energy.real,
        energy_imag=energy.imag,
        chi=chi.real,
        chi_imag=chi.imag,
    )


def switches(labels):
    """Count passages between opposite labels per chain, skipping neutral draws."""
    return [int(np.count_nonzero(np.diff(x[x != 0]))) for x in labels]


def diagnostics(x):
    """Keep chain offsets in the lag correlations; split R-hat also on the tail."""
    stats = summarize(x)
    centered = x - stats["mean"]
    variance = x.var()
    tail = x[:, x.shape[1] // 2 :]
    return dict(
        **stats,
        rhat=float(nk.stats.statistics(x).R_hat),
        tail_rhat=float(nk.stats.statistics(tail).R_hat),
        drift=float(2 * (tail.mean() - stats["mean"])),
        rho=[
            float((centered[:, :-k] * centered[:, k:]).mean() / variance)
            for k in (1, 16, 128)
        ],
    )


def collect(probe, ham, chiral, sweeps):
    """Continue native chains in fixed blocks; discard only on the first call."""
    if probe.sampler.reset_chains or sweeps % probe.chain_length:
        raise ValueError("Need persistent chains and whole measurement blocks")
    probe.chunk_size = CHUNK
    jax.block_until_ready(probe.sampler_state)
    sample_s = total_s = 0.0
    accepted = steps = 0
    blocks = []
    for i in range(sweeps // probe.chain_length):
        start = perf_counter()
        probe.sample(n_discard_per_chain=0 if i else probe.n_discard_per_chain)
        jax.block_until_ready(probe.samples)
        sample_s += perf_counter() - start
        energy, chi = measure(probe, ham, chiral)
        total_s += perf_counter() - start
        # MCState.sample resets the counters (but not configurations or RNG).
        accepted += int(probe.sampler_state.n_accepted)
        steps += int(probe.sampler_state.n_steps)
        blocks.append(observables(probe, energy, chi))

    expected = (sweeps + probe.n_discard_per_chain) * probe.sampler.n_chains
    if steps != expected * probe.sampler.sweep_size:
        raise RuntimeError("Unexpected proposal budget")
    series = {k: np.concatenate([b[k] for b in blocks], axis=1) for k in blocks[0]}
    return series, dict(
        chains=probe.sampler.n_chains,
        discard=probe.n_discard_per_chain,
        sweeps=sweeps,
        acceptance=accepted / steps,
        sample_s=sample_s,
        total_s=total_s,
    )


def report(series):
    """Measure sign and amplitude passages across the complete retained path."""
    m = series["m"]
    return dict(
        positive=float((m > 0).mean()),
        zero=float((m == 0).mean()),
        sign_switches=switches(np.sign(m)),
        core_switches=switches(np.sign(m) * (np.abs(m) >= 0.5)),
        # On this lattice |m| takes steps of 1/4. Skip 3/4 between the two cores.
        magnitude_switches=switches(np.sign(np.abs(m) - 0.75)),
        **{
            k: summarize(x) if k.endswith("_imag") else diagnostics(x)
            for k, x in series.items()
        },
    )


def compare(sweeps=2048, *, fit=None, seeds=SEEDS):
    """Cross fresh 16-chain runs at equal proposal budgets.

    Select one training fit or a subset of the four seeds for smaller batches.
    Retain the same warmup and order within each seed as in the full run.
    """
    seeds = set(seeds)
    if not seeds or not seeds.issubset(SEEDS):
        raise ValueError(f"Select at least one seed from {SEEDS}")
    if sweeps < 256:
        raise ValueError("Use at least 256 kept sweeps per chain")
    ham, hi, graph = chiral_spin_liquid(L, J=1.0, Jc=1.0, total_sz=0)
    chiral = obs_chiral(L, hi)
    if CHUNK <= max(ham.max_conn_size, chiral.max_conn_size):
        raise ValueError("Use a chunk larger than the padded connectivity")
    h = nk.sampler.MetropolisHamiltonian(hi, ham, n_chains=16)
    weights = chiral_exchange_weights(L, graph)
    samplers = {"hamiltonian": h}
    for name, p in (("weighted", 0.0), ("flip16", 1 / 16), ("flip4", 1 / 4)):
        samplers[name] = weighted_spin_exchange(
            hi, weights, flip_probability=p, n_chains=16
        )

    exchange = nk.sampler.MetropolisExchange(hi, graph=graph, d_max=1, n_chains=16)
    training = {"exchange": exchange, "hamiltonian": h}
    for trained in training if fit is None else (fit,):
        state, _ = train(ham, graph, training[trained], use_graph=True)
        snapshot = to_bytes(state.variables)
        digest = sha256(snapshot).hexdigest()[:16]
        order = list(samplers)
        for seed in (100041, *SEEDS):
            order = order[1:] + order[:1]
            if seed != 100041 and seed not in seeds:
                continue
            for name in order:
                probe = validation_state(state, samplers[name], seed)
                # Warm discard and continuation paths at production block shape.
                warmup = seed == 100041
                length = 2 * probe.chain_length if warmup else sweeps
                series, stats = collect(probe, ham, chiral, length)
                if any(to_bytes(s.variables) != snapshot for s in (probe, state)):
                    raise RuntimeError("Validation changed the trained variables")
                if not warmup:
                    yield dict(
                        train=trained,
                        sampler=name,
                        seed=seed,
                        snapshot=digest,
                        **stats,
                        **report(series),
                    )


if __name__ == "__main__":
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        for row in compare():
            print(
                json.dumps(row, allow_nan=False, separators=(",", ":")),
                file=output,
                flush=True,
            )
