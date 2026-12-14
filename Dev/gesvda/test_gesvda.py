"""Correctness of the gesvda FFI call against LAPACK; skipped without a CUDA device or the built library."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
gesvda = pytest.importorskip("gesvda")
pytestmark = pytest.mark.skipif(
    jax.default_backend() != "gpu" or not os.path.exists(gesvda._LIB), reason="needs a CUDA device and libgesvda_ffi.so"
)


# float32 gesvda diagonalises A^T A in single precision: singular values stay accurate, but the vectors
# of clustered singular values rotate within their cluster, so a Gaussian matrix (dense spectrum) is
# reconstructed only to about 1e-3. float64 is exact to rounding. Tolerances: (reconstruction, values).
TOL = {jnp.float64: (1e-10, 1e-8), jnp.float32: (5e-3, 1e-3)}


@pytest.mark.parametrize("shape", [(5, 32, 128), (3, 128, 32), (18, 54), (4, 2, 8, 16)])
@pytest.mark.parametrize("dtype", TOL)
def test_matches_lapack(shape, dtype):
    x = jax.random.normal(jax.random.key(0), shape, dtype)
    u, s, vh = jax.jit(gesvda.svd)(x)
    tol, stol = TOL[dtype]
    k = min(shape[-2:])
    assert u.shape == (*shape[:-2], shape[-2], k) and s.shape == (*shape[:-2], k) and vh.shape == (*shape[:-2], k, shape[-1])
    np.testing.assert_allclose(np.asarray(u * s[..., None, :] @ vh), np.asarray(x), atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(s), np.linalg.svd(np.asarray(x, np.float64), compute_uv=False), rtol=stol)
    eye = np.eye(k)
    np.testing.assert_allclose(np.asarray(jnp.swapaxes(u, -1, -2).conj() @ u), np.broadcast_to(eye, u.shape[:-2] + (k, k)), atol=tol)
    np.testing.assert_allclose(np.asarray(vh @ jnp.swapaxes(vh, -1, -2).conj()), np.broadcast_to(eye, vh.shape[:-2] + (k, k)), atol=tol)


def test_residuals_converged():
    x = jax.random.normal(jax.random.key(1), (7, 32, 128), jnp.float64)
    res, info = gesvda.residuals(x)
    assert res.shape == (7,) and info.shape == (7,)
    assert np.all(np.asarray(info) == 0)
    assert np.all(np.asarray(res) < 1e-10)
