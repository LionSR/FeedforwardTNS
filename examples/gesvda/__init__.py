"""Batched thin SVD through cuSOLVER ``gesvdaStridedBatched`` as an XLA FFI call.

``svd(x)`` has the signature of ``jnp.linalg.svd(x, full_matrices=False)`` over
any leading axes. CUDA only, float32 and float64. Build ``libgesvda_ffi.so`` with
``build.sh`` first; ``GESVDA_LIB`` may point elsewhere.

gesvda is NVIDIA's approximate SVD for tall matrices: it diagonalises A†A, so its
accuracy is that of the Gram-matrix route ``netketx.nn.svd_eigh``, not of a QR-based
SVD. In float32 the singular vectors of clustered singular values are accurate to
about 1e-3 only. ``residuals(x)`` returns the Frobenius residual and convergence
flag that cuSOLVER reports per matrix.
"""

import ctypes
import os
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp

LIBRARY = Path(
    os.environ.get("GESVDA_LIB", Path(__file__).with_name("libgesvda_ffi.so"))
)
_TARGETS = {jnp.dtype("float64"): "gesvda_f64", jnp.dtype("float32"): "gesvda_f32"}


@cache
def _register():
    library = ctypes.cdll.LoadLibrary(str(LIBRARY))
    for name in _TARGETS.values():
        capsule = jax.ffi.pycapsule(getattr(library, name))
        jax.ffi.register_ffi_target(name, capsule, platform="CUDA")


def _gesvda(x):
    """(U, S, Vh, residual, info) of wide matrices ``x`` (..., r, c), r <= c.

    Row-major (r, c) is the column-major tall c x r matrix M = xᵀ that gesvda
    wants. M = U_M S V_Mᵀ gives x = V_M S U_Mᵀ, so the row-major views of
    gesvda's V and U buffers are Uᵀ and Vh of x.
    """
    _register()
    *lead, r, c = x.shape
    batch = (x.size // (r * c),)
    out = (
        jax.ShapeDtypeStruct((*batch, r, r), x.dtype),
        jax.ShapeDtypeStruct((*batch, r), x.dtype),
        jax.ShapeDtypeStruct((*batch, r, c), x.dtype),
        jax.ShapeDtypeStruct(batch, jnp.float64),
        jax.ShapeDtypeStruct(batch, jnp.int32),
    )
    call = jax.ffi.ffi_call(_TARGETS[x.dtype], out)
    ut, s, vh, residual, info = call(x.reshape(*batch, r, c))
    u = jnp.swapaxes(ut, -1, -2)
    return tuple(a.reshape(*lead, *a.shape[1:]) for a in (u, s, vh, residual, info))


def _wide(x):
    return jnp.swapaxes(x, -1, -2) if x.shape[-2] > x.shape[-1] else x


def svd(x):
    """(U, S, Vh) like ``jnp.linalg.svd(x, full_matrices=False)``."""
    u, s, vh, _, _ = _gesvda(_wide(x))
    if x.shape[-2] > x.shape[-1]:
        u, vh = jnp.swapaxes(vh, -1, -2), jnp.swapaxes(u, -1, -2)
    return u, s, vh


def residuals(x):
    """‖A − U S Vh‖ in the Frobenius norm and cuSOLVER's flag (0: converged) per matrix."""
    return _gesvda(_wide(x))[3:]
