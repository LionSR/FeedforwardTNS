"""Batched thin SVD through cuSOLVER ``gesvdaStridedBatched`` as an XLA FFI call.

``svd(x)`` takes ``(..., r, c)`` and returns ``(U, S, Vh)`` with ``x = U @ diag(S) @ Vh``,
``U`` of shape ``(..., r, k)``, ``Vh`` of shape ``(..., k, c)``, ``k = min(r, c)``: the signature of
``jnp.linalg.svd(x, full_matrices=False)``, so it drops into ``netketx.nn.svd_safe``. Only CUDA, float32
and float64. Build ``libgesvda_ffi.so`` with ``build.sh`` first; ``GESVDA_LIB`` may point elsewhere.

gesvda is NVIDIA's approximate SVD for tall matrices: it diagonalises ``A^T A`` internally, so its
accuracy matches the Gram-matrix eigh route (``svd_type="eigh"``) rather than a QR-based SVD; in float32
the singular vectors of clustered singular values are only accurate to about 1e-3, so prefer float64.
Use ``residuals(x)`` to read back the per-matrix Frobenius residual and convergence flag it reports.
"""

from __future__ import annotations

import ctypes
import os

import jax
import jax.numpy as jnp

_LIB = os.environ.get("GESVDA_LIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgesvda_ffi.so"))
_TARGETS = {jnp.dtype("float64"): "gesvda_f64", jnp.dtype("float32"): "gesvda_f32"}
_registered = False


def _register():
    global _registered
    if _registered:
        return
    lib = ctypes.cdll.LoadLibrary(_LIB)
    for name in _TARGETS.values():
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(getattr(lib, name)), platform="CUDA")
    _registered = True


def _call(x):
    """FFI call on ``(b, r, c)`` with ``r <= c``. Returns ``(U, S, Vh, residual, info)``.

    Row-major ``(r, c)`` is the column-major ``c x r`` tall matrix ``M = x^T`` that gesvda wants:
    ``M = U_M S V_M^T`` gives ``x = V_M S U_M^T``, so the row-major views of gesvda's ``V`` and ``U``
    buffers are ``U^T`` and ``Vh`` of ``x``.
    """
    _register()
    b, r, c = x.shape
    out = (
        jax.ShapeDtypeStruct((b, r, r), x.dtype),
        jax.ShapeDtypeStruct((b, r), x.dtype),
        jax.ShapeDtypeStruct((b, r, c), x.dtype),
        jax.ShapeDtypeStruct((b,), jnp.float64),
        jax.ShapeDtypeStruct((b,), jnp.int32),
    )
    ut, s, vh, res, info = jax.ffi.ffi_call(_TARGETS[x.dtype], out)(x)
    return jnp.swapaxes(ut, -1, -2), s, vh, res, info


def _batched(x):
    """Flatten leading axes and orient as wide; return the unflatten/reorient closure."""
    *lead, r, c = x.shape
    x = x.reshape(-1, r, c)
    transposed = r > c
    if transposed:
        x = jnp.swapaxes(x, -1, -2)

    def restore(u, s, vh):
        if transposed:
            u, vh = jnp.swapaxes(vh, -1, -2), jnp.swapaxes(u, -1, -2)
        k = s.shape[-1]
        return u.reshape(*lead, r, k), s.reshape(*lead, k), vh.reshape(*lead, k, c)

    return x, restore


def svd(x):
    """``(U, S, Vh)`` like ``jnp.linalg.svd(x, full_matrices=False)``; batched over leading axes."""
    x, restore = _batched(x)
    u, s, vh, _, _ = _call(x)
    return restore(u, s, vh)


def residuals(x):
    """Per-matrix ``||A - U S Vh||_F`` and cuSOLVER ``info`` (0 = converged), shaped like the leading axes."""
    x, _ = _batched(x)
    _, _, _, res, info = _call(x)
    lead = x.shape[:-2]
    return res.reshape(lead), info.reshape(lead)
