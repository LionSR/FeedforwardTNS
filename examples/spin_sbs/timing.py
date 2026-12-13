"""Measure synchronized updates separately from validation runs."""

from math import isfinite
from statistics import median
from time import perf_counter

import jax
import netket as nk


def benchmark(driver, *, steps, blocks, sites):
    """Time complete VMC update blocks. The first update warms the same driver."""
    if steps < 1 or blocks < 1:
        raise ValueError("Benchmark steps and blocks must be positive.")
    state = driver.state
    jax.block_until_ready(state.parameters)

    def block(n):
        log = nk.logging.RuntimeLog()
        start = perf_counter()
        driver.run(n_iter=n, show_progress=False, out=log)
        jax.block_until_ready(state.parameters)
        duration = perf_counter() - start
        energy = float(log["Energy"].Mean[-1].real) / sites
        if not isfinite(energy):
            raise FloatingPointError("Nonfinite sampled energy; discard this run.")
        return duration, energy

    first, _ = block(1)
    warm_block, _ = block(steps)
    elapsed = []
    for _ in range(blocks):
        duration, energy = block(steps)
        elapsed.append(duration / steps)
    dt = median(elapsed)
    samplers = (
        {"Q": state, "P": state.diagonal}
        if hasattr(state, "diagonal")
        else {"psi": state}
    )
    return {
        "netket": nk.__version__,
        "jax": jax.__version__,
        "device": jax.devices()[0].device_kind,
        "device_count": jax.device_count(),
        "x64": jax.config.x64_enabled,
        "parameters": state.n_parameters,
        "first_update_s": first,
        "warm_block_s": warm_block,
        "median_step_s": dt,
        "block_step_s": elapsed,
        "last_train_energy_per_site": energy,
        "raw_draws_per_s": {name: v.n_samples / dt for name, v in samplers.items()},
        "last_acceptance": {
            name: float(v.sampler_state.acceptance) for name, v in samplers.items()
        },
    }
