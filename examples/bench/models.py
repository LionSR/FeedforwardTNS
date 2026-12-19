"""Forward pass, parameter gradient and per-sample Jacobian of one catalogue case."""

import resource
import sys
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import msgspec
import netket as nk

from netketx import experiment as x

OPS = ("forward", "gradient", "jacobian")


def build(ansatz: dict, problem: dict, dtype: str | None = None):
    """The Flax module of a case, its Hilbert space and whether it is a density operator."""
    if dtype:
        ansatz = ansatz | dict(dtype=dtype)
    ansatz = msgspec.convert(ansatz, x.AnyAnsatz)
    problem = msgspec.convert(problem, x.AnyProblem)
    hilbert = problem.hilbert()
    return ansatz.module(problem, hilbert), hilbert, ansatz.mixed


def _peaks() -> dict:
    """Peak device memory (where the backend reports it) and host memory, in GB."""
    stats = jax.devices()[0].memory_stats() or {}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        peak_gb=stats.get("peak_bytes_in_use", 0) / 2**30 or None,
        peak_rss_gb=rss / (2**30 if sys.platform == "darwin" else 2**20),
    )


def _timed(fn, *args, repeats: int) -> dict:
    """The compiling first call, then the median and minimum of ``repeats`` calls."""

    def call():
        start = perf_counter()
        jax.block_until_ready(fn(*args))
        return perf_counter() - start

    compile_s = call()
    times = [call() for _ in range(repeats)]
    return dict(compile_s=compile_s, median_s=median(times), min_s=min(times))


def error(e: Exception) -> dict:
    return dict(error=f"{type(e).__name__}: {str(e).splitlines()[0][:200]}")


def benchmark(
    model, hilbert, mixed: bool, *, batch=1024, jac_batch=256, repeats=20, ops=OPS
) -> dict:
    """Time ``ops`` of any module; an operation that fails records its error.

    Peaks are those of the process so far, so they are per operation only when
    each operation runs in its own process.
    """
    samples = hilbert.random_state(jax.random.key(0), (batch, 2 if mixed else 1))
    samples = samples.reshape(batch, -1)
    params = model.init(jax.random.key(1), samples)

    def per_sample(params, sample):
        y = model.apply(params, sample[None])[0]
        return jnp.stack([y.real, y.imag]) if jnp.iscomplexobj(y) else y

    functions = dict(
        forward=(model.apply, samples),
        gradient=(jax.grad(lambda p, s: jnp.sum(model.apply(p, s).real)), samples),
        jacobian=(
            jax.vmap(jax.jacrev(per_sample), in_axes=(None, 0)),
            samples[:jac_batch],
        ),
    )
    out = dict(n_params=sum(p.size for p in jax.tree.leaves(params)))
    for op in ops:
        fn, argument = functions[op]
        try:
            out[op] = _timed(jax.jit(fn), params, argument, repeats=repeats)
        except Exception as e:  # out of memory, or a kernel the backend lacks
            out[op] = error(e)
        out[op] |= _peaks()
    return out


def meta() -> dict:
    return dict(
        device=jax.devices()[0].device_kind,
        device_count=jax.device_count(),
        jax=jax.__version__,
        netket=nk.__version__,
        python=sys.version.split()[0],
    )
