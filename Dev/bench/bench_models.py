"""Time the forward pass, the parameter gradient and the per-sample Jacobian of the netketx models.

    python bench_models.py --out results.json [--batch 1024] [--jac-batch 256] [--repeats 20]
                           [--cases table|sweep|big] [--only MPSOpen,DiagSBS] [--skip ...]
                           [--ops forward,gradient,jacobian] [--isolate [--per-op]] [--no-x64]

Cases live in ``cases.py``. One JSON file per run: ``meta`` (device, versions, batch sizes) and ``results`` keyed by case
name, each with ``n_params`` and, per operation, ``compile_s``, ``median_s``, ``min_s``,
``peak_gb`` (device peak from ``memory_stats``) and ``peak_rss_gb`` (host). ``--isolate`` runs
every case in a fresh process so the allocator and the peak statistics start from zero;
``--per-op`` does the same per operation. Compare two runs with ``compare.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from cases import CASES, select

OPS = ("forward", "gradient", "jacobian")


# ----------------------------------------------------------------------------- measurement


def device_peak_gb() -> float | None:
    """Peak device bytes in use since the process started, if the backend reports it."""
    import jax

    try:
        stats = jax.devices()[0].memory_stats() or {}
    except Exception:
        return None
    return round(stats["peak_bytes_in_use"] / 2**30, 2) if "peak_bytes_in_use" in stats else None


def host_peak_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / 2**30 if sys.platform == "darwin" else rss / 2**20, 2)


def timed(fn, *args, repeats: int) -> dict:
    """Compile (first call), then median and minimum wall time of ``repeats`` calls, in seconds."""
    import jax

    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    compile_s = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t0)
    return {"compile_s": compile_s, "median_s": statistics.median(times), "min_s": min(times)}


def benchmark(model, mixed: bool, *, batch: int, jac_batch: int, repeats: int, ops=OPS) -> dict:
    """Time the requested operations of one model; a failing operation records its error."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    hilbert = model.hilbert
    x = hilbert.random_state(jax.random.key(0), (batch, 2 if mixed else 1)).reshape(batch, -1)
    params = model.init(jax.random.key(1), x)

    def log_psi(p, x):
        return model.apply(p, x)

    def loss(p, x):
        return jnp.sum(log_psi(p, x).real)

    def per_sample(p, x1):
        y = log_psi(p, x1[None])[0]
        return jnp.stack([y.real, y.imag]) if jnp.iscomplexobj(y) else y[None]

    functions = {
        "forward": (jax.jit(log_psi), x),
        "gradient": (jax.jit(jax.grad(loss)), x),
        "jacobian": (jax.jit(jax.vmap(jax.jacrev(per_sample), in_axes=(None, 0))), x[:jac_batch]),
    }
    out = {"n_params": sum(int(np.prod(p.shape)) for p in jax.tree.leaves(params))}
    for op in ops:
        fn, arg = functions[op]
        try:
            out[op] = timed(fn, params, arg, repeats=repeats)
        except Exception as e:
            out[op] = {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"}
        out[op].update(peak_gb=device_peak_gb(), peak_rss_gb=host_peak_gb())
    return out


def benchmark_isolated(name: str, ops, argv: list[str]) -> tuple[dict | None, dict]:
    """Run this script in a child process for one case and one set of operations.

    Returns the child's meta (None if it produced none) and the case result. The parent never
    initialises JAX itself: a second XLA client in the same cgroup can exhaust the thread limit.
    """
    fd, tmp = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    cmd = [sys.executable, __file__, *argv, "--out", tmp, "--only", name, "--ops", ",".join(ops)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    meta = None
    try:
        with open(tmp) as fh:
            data = json.load(fh)
        meta, result = data["meta"], data["results"][name]
    except Exception:
        lines = [l for l in proc.stderr.strip().splitlines() if not l.startswith(("W0", "I0", "    @"))]
        result = {"error": f"process exit {proc.returncode}: {(lines or ['no output'])[-1][:300]}"}
    finally:
        os.unlink(tmp)
    if "error" in result:  # the whole case failed: charge it to every requested operation
        result = {op: {"error": result["error"]} for op in ops}
    return meta, result


# ----------------------------------------------------------------------------- driver


def summarize(name: str, r: dict) -> str:
    def ms(op):
        v = r.get(op, {})
        return f"{1e3 * v['median_s']:8.2f} ms" if "median_s" in v else ("    skip   " if op not in r else "   ERROR   ")

    def mem(op):
        v = r.get(op, {})
        if v.get("peak_gb") is not None:
            return f"{v['peak_gb']:.2f}"
        return f"rss {v['peak_rss_gb']:.1f}" if v.get("peak_rss_gb") else "-"

    line = f"{name:32s} fwd {ms('forward')}  grad {ms('gradient')}  jac {ms('jacobian')}  peak GB {'/'.join(mem(o) for o in OPS)}"
    errors = [f"    {op}: {r[op]['error'][:160]}" for op in OPS if "error" in r.get(op, {})]
    return "\n".join([line, *errors])


def collect_meta(args) -> dict:
    """Device, library versions and the run's batch sizes; initialises the JAX backend."""
    import jax
    import netket as nk

    return {
        "label": args.label, "host": platform.node(), "device": jax.devices()[0].device_kind,
        "device_count": jax.device_count(), "jax": jax.__version__, "netket": nk.__version__,
        "python": sys.version.split()[0], "x64": jax.config.x64_enabled, "cases": args.cases,
        "batch": args.batch, "jac_batch": args.jac_batch, "repeats": args.repeats,
    }


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="JSON output file")
    p.add_argument("--cases", default="table", choices=sorted(CASES))
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--jac-batch", type=int, default=256)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--only", default="", help="comma-separated model families or full case names")
    p.add_argument("--skip", default="", help="comma-separated model families")
    p.add_argument("--ops", default=",".join(OPS))
    p.add_argument("--isolate", action="store_true", help="one child process per case")
    p.add_argument("--per-op", action="store_true", help="with --isolate: one child process per case and operation")
    p.add_argument("--no-x64", action="store_true")
    p.add_argument("--label", default="", help="free text stored in meta (e.g. the git branch)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if not args.isolate:
        import jax

        jax.config.update("jax_enable_x64", not args.no_x64)
    ops = tuple(o.strip() for o in args.ops.split(","))
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    meta = None if args.isolate else collect_meta(args)
    if meta:
        print(json.dumps(meta), flush=True)
    child_argv = [a for a in (argv if argv is not None else sys.argv[1:]) if a not in ("--isolate", "--per-op")]
    for flag in ("--out", "--only", "--ops"):
        if flag in child_argv:
            i = child_argv.index(flag)
            del child_argv[i:i + 2]
    op_sets = [[op] for op in ops] if args.per_op else [list(ops)]

    results = {}
    for name, factory, mixed in select(CASES[args.cases](), only, skip):
        if args.isolate:
            r = {}
            for subset in op_sets:
                child_meta, part = benchmark_isolated(name, subset, child_argv)
                meta = meta or child_meta
                r.update(part)
        else:
            try:
                r = benchmark(factory(), mixed, batch=args.batch, jac_batch=args.jac_batch, repeats=args.repeats, ops=ops)
            except Exception as e:
                r = {op: {"error": f"{type(e).__name__}: {str(e)[:300]}"} for op in ops}
        results[name] = r
        print(summarize(name, r), flush=True)
        with open(args.out, "w") as fh:
            json.dump({"meta": meta, "results": results}, fh, indent=1)


if __name__ == "__main__":
    main()
