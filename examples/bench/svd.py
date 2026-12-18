"""Batched thin SVD of wide matrices at the PEPS truncation shapes: routes compared.

Every route takes ``batch`` matrices (n, nD) with n = 2 D², the two-site block of
a boundary truncation, and returns (U, S, Vh):

    gram_eigh      eigh of A A†, the algorithm of ``netketx.nn.svd_eigh``
    lapack         ``jnp.linalg.svd``, the backend's own SVD
    qdwh           JAX's QDWH polar decomposition followed by eigh, vmapped
    chol_qdwh      QDWH with Cholesky steps only, then eigh of the Hermitian factor
    newton_schulz  polar factor by Newton-Schulz iteration (matmul only), then eigh

Accuracy is measured against float64 LAPACK on the host.
"""

from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.tpu.linalg.svd import svd as qdwh_svd
from jax.lax import linalg as lax_linalg

jax.config.update("jax_enable_x64", True)


def H(a):
    return jnp.swapaxes(a, -1, -2).conj()


def _eigh(h, jacobi=False):
    """Eigenvalues in descending order and their vectors."""
    if jacobi:
        jacobi = lax_linalg.EighImplementation.JACOBI
        v, w = lax_linalg.eigh(h, implementation=jacobi)
    else:
        w, v = jnp.linalg.eigh(h)
    return w[..., ::-1], v[..., ::-1]


def gram_eigh(a, eigh):
    """As ``netketx.nn.svd_eigh``: values that squaring loses are exact zeros."""
    e, u = eigh(a @ H(a))
    keep = e[..., :1] * e.shape[-1] * jnp.finfo(e.dtype).eps < e
    s = jnp.sqrt(jnp.where(keep, e, 0))
    return u, s, jnp.where(keep, 1 / jnp.where(keep, s, 1), 0)[..., None] * (H(u) @ a)


def lapack(a, eigh):
    return jnp.linalg.svd(a, full_matrices=False)


def qdwh(a, eigh):
    return jax.vmap(partial(qdwh_svd, full_matrices=False, compute_uv=True))(a)


def _from_polar(a, unitary, eigh):
    """A† = unitary h with h = v s v†, so A = v s (unitary v)†."""
    h = H(unitary) @ H(a)
    s, v = eigh((h + H(h)) / 2)
    return v, s, H(unitary @ v)


def chol_qdwh(a, eigh, iterations=6, lower=1e-3):
    """``lower`` bounds the smallest singular value of the scaled matrix from below."""
    x = H(a)
    norms = [jnp.linalg.norm(x, ord=p, axis=(-2, -1)) for p in (1, jnp.inf)]
    u = x / jnp.sqrt(norms[0] * norms[1])[..., None, None]
    eye = jnp.eye(x.shape[-1], dtype=x.dtype)
    l = lower
    for _ in range(iterations):
        d = (4 * (1 - l**2) / l**4) ** (1 / 3)
        a_ = (1 + d) ** 0.5
        a_ += 0.5 * (8 - 4 * d + 8 * (2 - l**2) / (l**2 * (1 + d) ** 0.5)) ** 0.5
        b = (a_ - 1) ** 2 / 4
        c = a_ + b - 1
        factor = jnp.linalg.cholesky(eye + c * (H(u) @ u))
        inverse = jax.scipy.linalg.cho_solve((factor, True), H(u))
        u = (b / c) * u + (a_ - b / c) * H(inverse)
        l = min(1.0, l * (a_ + b * l**2) / (1 + c * l**2))
    return _from_polar(a, u, eigh)


def newton_schulz(a, eigh, iterations=14):
    x = H(a)
    u = x / jnp.linalg.norm(x, axis=(-2, -1), keepdims=True)
    for _ in range(iterations):
        u = 1.5 * u - 0.5 * u @ (H(u) @ u)
    return _from_polar(a, u, eigh)


ROUTES = dict(
    gram_eigh=gram_eigh,
    lapack=lapack,
    qdwh=qdwh,
    chol_qdwh=chol_qdwh,
    newton_schulz=newton_schulz,
)


def matrices(key, batch, n, m, dtype, condition):
    """Random (n, m) matrices with geometric singular values from 1 to 1/condition."""
    keys = jax.random.split(key)
    s = jnp.logspace(0, -np.log10(condition), n)
    left, _ = jnp.linalg.qr(jax.random.normal(keys[0], (batch, n, n)))
    right, _ = jnp.linalg.qr(jax.random.normal(keys[1], (batch, m, n)))
    return ((left * s) @ H(right)).astype(dtype)


def accuracy(a, u, s, vh) -> dict:
    """Worst errors over the batch, in float64 on the host."""
    a, u, s, vh = (np.asarray(v, np.float64) for v in (a, u, s, vh))
    exact = np.linalg.svd(a, compute_uv=False)
    norm = partial(np.linalg.norm, axis=(-2, -1))
    return dict(
        singular_values=np.max(np.abs(s - exact) / exact[..., :1]),
        smallest=np.max(np.abs(s[..., -1] - exact[..., -1]) / exact[..., -1]),
        residual=np.max(norm(a - (u * s[..., None, :]) @ vh) / norm(a)),
        orthogonality=np.max(norm(H(u) @ u - np.eye(u.shape[-1]))),
    )


def run(batch, dtype, bond_dims, conditions, repeats, skip=(), jacobi=False):
    """One record per bond dimension, condition number and route."""
    eigh = partial(_eigh, jacobi=jacobi)
    device = jax.devices()[0].device_kind
    for D in bond_dims:
        n, m = 2 * D**2, 2 * D**3
        for condition in conditions:
            a = matrices(jax.random.key(0), batch, n, m, dtype, condition)
            for name in (r for r in ROUTES if r not in skip):
                row = dict(D=D, shape=(n, m), condition=condition, route=name)
                route = jax.jit(partial(ROUTES[name], eigh=eigh))
                try:
                    factors = jax.block_until_ready(route(a))
                    start = perf_counter()
                    for _ in range(repeats):
                        factors = jax.block_until_ready(route(a))
                    ms = 1e3 * (perf_counter() - start) / repeats
                    errors = {k: float(v) for k, v in accuracy(a, *factors).items()}
                    yield row | dict(device=device, ms=ms) | errors
                except Exception as e:  # a route the backend does not implement
                    yield row | dict(error=f"{type(e).__name__}: {e}"[:200])
