"""Small, reproducible spin-SBS experiments. All physics is sampled, including validation."""

from contextlib import redirect_stdout
import sys

import jax
import netket as nk
import numpy as np

from .ising import FIELD, make_driver, system


def summarize(values):
    """Use independent chain means for the standard error, not individual draws."""
    chains = np.asarray(values, dtype=float)
    if chains.ndim != 2 or min(chains.shape) < 2 or not np.isfinite(chains).all():
        raise ValueError("Need finite measurements on multiple chains and steps.")
    means = chains.mean(axis=1)
    return dict(
        mean=float(means.mean()), se=float(means.std(ddof=1) / np.sqrt(len(means)))
    )


def measure(state, *, seed, n_samples, L, discard=32, diagnostics=False):
    """Freeze parameters, start fresh chains, measure three quantities with one H evaluation."""
    mixed = isinstance(state, nk.vqs.MCMixedState)
    options = dict(
        variables=state.variables,
        n_samples=n_samples,
        n_discard_per_chain=discard,
        seed=seed,
        sampler_seed=seed,
    )
    if mixed:
        probe = nk.vqs.MCMixedState(
            state.sampler,
            state.model,
            sampler_diag=state.sampler_diag,
            n_samples_diag=n_samples,
            n_discard_per_chain_diag=discard,
            **options,
        )
        physical = probe.diagonal
    else:
        probe = nk.vqs.MCState(state.sampler, state.model, **options)
        physical = probe
    graph, _, ham = system(L)
    energy = np.asarray(probe.local_estimators(ham)).real
    spins = np.asarray(physical.samples)
    i, j = np.asarray(graph.edges()).T
    zz = (spins[..., i] * spins[..., j]).mean(-1)
    # H = -sum_edges zz - 3 sum_i x. Reuse the same draws for the two terms.
    mx = -(energy + len(i) * zz) / (FIELD * L**2)
    result = dict(
        energy=summarize(energy / L**2),
        mx=summarize(mx),
        zz=summarize(zz),
        rhat=float(nk.stats.statistics(energy).R_hat),
        acceptance=float(physical.sampler_state.acceptance),
    )
    if mixed:
        left, right = np.split(np.asarray(probe.samples), 2, axis=-1)
        result.update(
            q_acceptance=float(probe.sampler_state.acceptance),
            q_offdiag=float(np.any(left != right, axis=-1).mean()),
        )
    else:
        result["variance_per_site"] = float(energy.var() / L**2)
    if diagnostics:
        from .diagnostics import diagnose

        with redirect_stdout(sys.stderr):
            result["diagnostics"] = diagnose(probe, ham, seed=seed + 1)
    return result


def experiment(
    *,
    encoder="graph",
    beta_r=None,
    seed=42,
    L=3,
    pattern="lines",
    bond_dim=2,
    steps=60,
    chains=16,
    samples=128,
    validation=2048,
    lr=None,
    shift=0.05,
    initial_overlap=None,
    minsr=True,
    benchmark=0,
    diagnostics=False,
    auto_chunk=False,
    log_prefix=None,
):
    """One fixed-budget experiment. History is pre-update, validation is post-update."""
    if steps < 1 or chains < 2 or validation % chains or validation < 2 * chains:
        raise ValueError(
            "Use positive steps and at least two validation draws per chain."
        )
    if lr is None:
        lr = 0.02 if beta_r is None else 0.002
    if initial_overlap is None:
        initial_overlap = 0.0 if beta_r is None else 0.6
    config = dict(
        initial_overlap=initial_overlap,
        encoder=encoder,
        beta_r=beta_r,
        seed=seed,
        L=L,
        pattern=pattern,
        bond_dim=bond_dim,
        chains=chains,
        samples=samples,
        lr=lr,
        shift=shift,
        minsr=minsr,
    )
    with redirect_stdout(sys.stderr):
        driver = make_driver(**config)
    if benchmark and (diagnostics or auto_chunk or log_prefix):
        raise ValueError(
            "Benchmark runs exclude adaptive diagnostics, tuning and file logging."
        )
    if benchmark:
        from .timing import benchmark as time_updates

        return dict(
            config=dict(**config, steps=steps, blocks=benchmark),
            **time_updates(driver, steps=steps, blocks=benchmark, sites=L**2),
        )

    if auto_chunk:
        config["auto_chunk"] = True
    if diagnostics:
        config["diagnostics"] = True
    return dict(
        config=dict(**config, steps=steps, validation=validation),
        **fit(
            driver,
            L=L,
            steps=steps,
            seed=seed,
            validation=validation,
            diagnostics=diagnostics,
            auto_chunk=auto_chunk,
            log_prefix=log_prefix,
        ),
    )


def fit(
    driver,
    *,
    L,
    steps,
    seed,
    validation,
    diagnostics=False,
    auto_chunk=False,
    log_prefix=None,
):
    """Train for a fixed number of updates, then validate the frozen state."""
    if auto_chunk and isinstance(driver.state, nk.vqs.MCMixedState):
        raise ValueError(
            "AutoChunkSize tunes ground-state VMC; set chunk_size_grad for Rényi."
        )
    log = nk.logging.RuntimeLog()
    outputs = [log]
    if log_prefix is not None:
        outputs.append(nk.logging.JsonLog(log_prefix, mode="append", save_params=False))
    callback = nk.callbacks.AutoChunkSize() if auto_chunk else None
    with redirect_stdout(sys.stderr):
        driver.run(n_iter=steps, out=outputs, show_progress=False, callback=callback)
    history = np.asarray(log["Energy"].Mean).real / L**2
    if not np.isfinite(history).all():
        raise FloatingPointError("Training energy is nonfinite.")
    obs = measure(
        driver.state,
        seed=seed + 100000,
        n_samples=validation,
        L=L,
        diagnostics=diagnostics,
    )
    if diagnostics:
        elapsed = np.asarray(log["wallclock"].value)
        obs["wallclock_s"] = (elapsed - elapsed[0]).tolist()
    return dict(
        netket=nk.__version__,
        jax=jax.__version__,
        backend=jax.default_backend(),
        parameters=driver.state.n_parameters,
        history=history.tolist(),
        **obs,
    )
