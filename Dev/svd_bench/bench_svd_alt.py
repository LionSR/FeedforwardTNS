"""Batched SVD alternatives at PEPS truncation shapes: speed and accuracy on one GPU.

Methods (all batched over `batch` matrices of shape n x nD, n = 2 D^2):
  gram_eigh    eigh of A A^T (what svd_type="eigh" does); V^T = S^-1 U^T A
  cusolver     jnp.linalg.svd (per-matrix loop above 32x32; reference for accuracy)
  tpu_svd      jax._src.tpu.linalg.svd.svd vmapped: QDWH polar (QR then Cholesky steps) + eigh
  chol_qdwh    our QDWH polar with Cholesky steps only (batched potrf) + eigh of the Hermitian factor
  newton_schulz polar by Newton-Schulz matmul iteration + eigh
Accuracy against float64 LAPACK on the host: max relative error of singular values (scaled by s_1),
relative residual ||A - U S V^T||_F / ||A||_F, orthogonality ||U^T U - I||.
"""
import argparse, time
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax._src.tpu.linalg import svd as tpu_svd_mod


EIGH_IMPL = {"impl": None}  # None = backend default; "jacobi" = lax.linalg EighImplementation.JACOBI (batched on ROCm)


def _eigh(h):
    if EIGH_IMPL["impl"] == "jacobi":
        from jax._src.lax import linalg as lax_linalg
        v, w = lax_linalg.eigh(h, implementation=lax_linalg.EighImplementation.JACOBI)
        return w, v
    return jnp.linalg.eigh(h)


def gram_eigh(a):  # a: (..., n, m) with n <= m
    s2, u = _eigh(a @ jnp.swapaxes(a, -1, -2).conj())
    s2, u = s2[..., ::-1], u[..., ::-1]
    s = jnp.sqrt(jnp.clip(s2, 0))
    vt = (jnp.swapaxes(u, -1, -2).conj() @ a) / s[..., None]
    return u, s, vt


def cusolver(a):
    u, s, vt = jnp.linalg.svd(a, full_matrices=False)
    return u, s, vt


def tpu_svd(a):
    f = lambda x: tpu_svd_mod.svd(x, full_matrices=False, compute_uv=True)
    u, s, vt = jax.vmap(f)(a)
    return u, s, vt


def _polar_to_svd(a, up):
    # a (..., n, m) wide: a = up @ h with h = up^T a? For wide a use a^T = up h. We work with x = a^T (m x n, tall).
    h = jnp.swapaxes(up, -1, -2).conj() @ jnp.swapaxes(a, -1, -2).conj()  # n x n Hermitian PSD
    h = 0.5 * (h + jnp.swapaxes(h, -1, -2).conj())
    s, v = _eigh(h)
    s, v = s[..., ::-1], v[..., ::-1]
    # a^T = up h = up v s v^T  =>  a = v s (up v)^T : U = v, V = up v
    u = v
    vt = jnp.swapaxes(up @ v, -1, -2).conj()
    return u, s, vt


def chol_qdwh(a, iters=6):
    x = jnp.swapaxes(a, -1, -2).conj()  # tall m x n
    m, n = x.shape[-2], x.shape[-1]
    alpha = jnp.sqrt(jnp.linalg.norm(x, ord=1, axis=(-2, -1)) * jnp.linalg.norm(x, ord=jnp.inf, axis=(-2, -1)))
    u = x / alpha[..., None, None]
    l = 1e-3  # assumed lower bound of the smallest singular value after scaling
    eye = jnp.eye(n, dtype=x.dtype)
    for _ in range(iters):
        d = (4 * (1 - l * l) / (l ** 4)) ** (1 / 3)
        aa = jnp.sqrt(1 + d) + 0.5 * jnp.sqrt(8 - 4 * d + 8 * (2 - l * l) / (l * l * jnp.sqrt(1 + d)))
        bb = (aa - 1) ** 2 / 4
        cc = aa + bb - 1
        z = eye + cc * (jnp.swapaxes(u, -1, -2).conj() @ u)
        w = jnp.linalg.cholesky(z)
        # u_new = (b/c) u + (a - b/c) u z^-1
        ui = jax.scipy.linalg.cho_solve((jnp.swapaxes(w, -1, -2).conj(), False), jnp.swapaxes(u, -1, -2).conj())
        u = (bb / cc) * u + (aa - bb / cc) * jnp.swapaxes(ui, -1, -2).conj()
        l = l * (aa + bb * l * l) / (1 + cc * l * l)
    return _polar_to_svd(a, u)


def newton_schulz(a, iters=14):
    x = jnp.swapaxes(a, -1, -2).conj()
    nrm = jnp.linalg.norm(x, axis=(-2, -1), keepdims=True)
    u = x / nrm  # ||u||_2 <= 1
    for _ in range(iters):
        u = 1.5 * u - 0.5 * u @ (jnp.swapaxes(u, -1, -2).conj() @ u)
    return _polar_to_svd(a, u)


try:  # optional cuSOLVER gesvdaStridedBatched extension; set GESVDA_DIR to the folder holding gesvda.py
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.environ.get("GESVDA_DIR", _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "gesvda")))
    from gesvda import svd_gesvda as _svd_gesvda

    def ffi_gesvda(a):
        u, s, vt, res, info = _svd_gesvda(a)
        return u, s, vt
    HAVE_GESVDA = True
except Exception as _e:  # no library built or not CUDA
    HAVE_GESVDA = False
    print("gesvda FFI not available:", _e)


METHODS = {"gram_eigh": gram_eigh, "cusolver": cusolver, "tpu_svd": tpu_svd, "chol_qdwh": chol_qdwh, "newton_schulz": newton_schulz}
if HAVE_GESVDA:
    METHODS["ffi_gesvda"] = ffi_gesvda


def make(key, batch, n, m, dtype, cond):
    """Random n x m with geometric singular values from 1 to 1/cond."""
    k1, k2 = jax.random.split(key)
    s = jnp.logspace(0, -np.log10(cond), n, dtype=jnp.float64)
    q1, _ = jnp.linalg.qr(jax.random.normal(k1, (batch, n, n), jnp.float64))
    q2, _ = jnp.linalg.qr(jax.random.normal(k2, (batch, m, n), jnp.float64))
    a = (q1 * s) @ jnp.swapaxes(q2, -1, -2)
    return a.astype(dtype)


def accuracy(a, u, s, vt):
    a64 = np.asarray(a, np.float64)
    s_ref = np.linalg.svd(a64, compute_uv=False)
    s_np = np.asarray(s, np.float64)
    sv_err = np.max(np.abs(s_np - s_ref) / s_ref[..., :1])
    rec = np.asarray(u, np.float64) * s_np[..., None, :] @ np.asarray(vt, np.float64)
    res = np.max(np.linalg.norm(a64 - rec, axis=(-2, -1)) / np.linalg.norm(a64, axis=(-2, -1)))
    un = np.asarray(u, np.float64)
    orth = np.max(np.linalg.norm(np.swapaxes(un, -1, -2) @ un - np.eye(un.shape[-1]), axis=(-2, -1)))
    small = np.max(np.abs(s_np[..., -1] - s_ref[..., -1]) / s_ref[..., -1])
    return sv_err, res, orth, small


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--Ds", default="4,6,8")
    p.add_argument("--conds", default="1e2,1e8")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--skip", default="")
    p.add_argument("--max-cusolver-D", type=int, default=6)
    p.add_argument("--eigh", default="default", choices=["default", "jacobi"], help="eigh implementation used by the eigh-based routes")
    args = p.parse_args()
    EIGH_IMPL["impl"] = None if args.eigh == "default" else args.eigh
    dtype = jnp.float32 if args.dtype == "float32" else jnp.float64
    print(f"jax {jax.__version__} backend {jax.default_backend()} {jax.devices()[0].device_kind}; batch {args.batch} {args.dtype}; eigh {args.eigh}")
    print(f"{'D':>2} {'matrix':>9} {'cond':>5} {'method':>14} {'ms/batch':>10} {'sv err':>9} {'residual':>9} {'orth':>9} {'s_min err':>9}")
    key = jax.random.key(0)
    for D in map(int, args.Ds.split(",")):
        n, m = 2 * D * D, 2 * D * D * D
        for cond in map(float, args.conds.split(",")):
            a = make(key, args.batch, n, m, dtype, cond)
            for name, fn in METHODS.items():
                if name in args.skip.split(",") or (name == "cusolver" and D > args.max_cusolver_D):
                    continue
                f = jax.jit(fn)
                try:
                    out = jax.block_until_ready(f(a))
                    t0 = time.perf_counter()
                    for _ in range(args.repeats):
                        out = jax.block_until_ready(f(a))
                    ms = 1e3 * (time.perf_counter() - t0) / args.repeats
                    acc = accuracy(a, *out)
                    if name == "ffi_gesvda":
                        _, _, _, res, info = _svd_gesvda(a)
                        print(f"   gesvda reports max residual {float(jnp.max(res)):.1e}, max info {int(jnp.max(info))}", flush=True)
                    print(f"{D:>2} {f'{n}x{m}':>9} {cond:>5.0e} {name:>14} {ms:>10.2f} {acc[0]:>9.1e} {acc[1]:>9.1e} {acc[2]:>9.1e} {acc[3]:>9.1e}", flush=True)
                except Exception as e:
                    print(f"{D:>2} {f'{n}x{m}':>9} {cond:>5.0e} {name:>14} FAILED {type(e).__name__}: {str(e).splitlines()[0][:80]}", flush=True)


if __name__ == "__main__":
    main()
