"""Time batched eigh / SVD / QR at the matrix shapes of the PEPS boundary-MPS truncation.

The truncation in ``netketx.models.peps`` decomposes a ``(D*Dmax, D*D*Dmax)`` matrix per
sample and per column. With ``svd_type="eigh"`` that is an eigh of the
``(D*Dmax, D*Dmax)`` Gram matrix, vmapped over the samples.

What to look for on a GPU: the time per matrix should grow smoothly through n = 32.
Before JAX 0.7.2 (or with cuSOLVER < 11.7.1, i.e. CUDA < 12.6.2) eigh falls back to one
cuSOLVER call per matrix above 32x32, and the time jumps by orders of magnitude there.

    python Dev/svd_bench/bench_batched_linalg.py                # float64, batch 1024
    python Dev/svd_bench/bench_batched_linalg.py --dtype float32 --batch 4096
"""

import argparse
import contextlib
import time
from importlib import metadata

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
from jax.lax import linalg as lax_linalg  # noqa: E402


def gram_eigh(a):
    return jnp.linalg.eigh(a @ jnp.swapaxes(a, -1, -2))


def gram_eigh_jacobi(a):
    gram = a @ jnp.swapaxes(a, -1, -2)
    return lax_linalg.eigh(gram, implementation=lax_linalg.EighImplementation.JACOBI)


def svd_with(algorithm):
    def svd(a):
        return lax_linalg.svd(a, full_matrices=False, algorithm=algorithm)

    return svd


def qr(a):
    # QR of the tall side, as a canonicalization step would use it.
    return jnp.linalg.qr(jnp.swapaxes(a, -1, -2))


def time_call(fn, a, repeats):
    """Return (seconds per call, error message). Compilation is excluded."""
    fn = jax.jit(fn)
    try:
        jax.block_until_ready(fn(a))
    except Exception as err:  # an algorithm that this backend does not implement
        return None, f"{type(err).__name__}: {str(err).splitlines()[0][:60]}"
    start = time.perf_counter()
    for _ in range(repeats):
        jax.block_until_ready(fn(a))
    return (time.perf_counter() - start) / repeats, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=1024, help="number of samples")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--c", type=int, default=2, help="Dmax = c * D")
    parser.add_argument("--Dmin", type=int, default=2)
    parser.add_argument(
        "--Dmax", type=int, default=8, help="largest PEPS bond dimension D"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-svd", action="store_true", help="only time eigh and QR")
    args = parser.parse_args()

    on_gpu = jax.default_backend() != "cpu"
    print(
        f"jax {jax.__version__}, backend {jax.default_backend()}, devices {jax.devices()}"
    )
    for package in ("nvidia-cusolver-cu12", "nvidia-cusolver-cu13", "nvidia-cusolver"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            print(
                f"{package} {metadata.version(package)}  (batched eigh needs >= 11.7.1)"
            )

    methods = {"eigh(A A^T)": gram_eigh, "qr": qr}
    if on_gpu:
        methods["eigh jacobi"] = gram_eigh_jacobi
    if not args.skip_svd:
        methods["svd default"] = svd_with(None)
        if on_gpu:
            methods["svd qr"] = svd_with(lax_linalg.SvdAlgorithm.QR)
            methods["svd polar"] = svd_with(lax_linalg.SvdAlgorithm.POLAR)

    print(f"batch {args.batch}, {args.dtype}; milliseconds per batched call")
    print(f"{'D':>2} {'matrix':>12} " + " ".join(f"{name:>12}" for name in methods))
    key = jax.random.key(0)
    for D in range(args.Dmin, args.Dmax + 1):
        n = D * args.c * D
        a = jax.random.normal(key, (args.batch, n, n * D), dtype=args.dtype)
        cells = []
        notes = []
        for name, fn in methods.items():
            seconds, error = time_call(fn, a, args.repeats)
            cells.append(
                f"{'n/a':>12}" if seconds is None else f"{seconds * 1e3:12.2f}"
            )
            if error:
                notes.append(f"   {name}: {error}")
        print(f"{D:>2} {f'{n}x{n * D}':>12} " + " ".join(cells))
        if args.Dmin == D:
            for note in notes:
                print(note)


if __name__ == "__main__":
    main()
