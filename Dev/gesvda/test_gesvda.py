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


@pytest.mark.parametrize("shape", [(5, 32, 128), (3, 128, 32), (18, 54), (4, 2, 8, 16)])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_matches_lapack(shape, dtype):
    x = jax.random.normal(jax.random.key(0), shape, dtype)
    u, s, vh = jax.jit(gesvda.svd)(x)
    tol = 1e-10 if dtype == jnp.float64 else 1e-4
    np.testing.assert_allclose(np.asarray(u * s[..., None, :] @ vh), np.asarray(x), atol=tol, rtol=tol)
    np.testing.assert_allclose(np.asarray(s), np.linalg.svd(np.asarray(x, np.float64), compute_uv=False), rtol=1e-6 if dtype == jnp.float64 else 1e-3)
    k = min(shape[-2:])
    eye = np.eye(k)
    np.testing.assert_allclose(np.asarray(jnp.swapaxes(u, -1, -2).conj() @ u), np.broadcast_to(eye, u.shape[:-2] + (k, k)), atol=tol)
    np.testing.assert_allclose(np.asarray(vh @ jnp.swapaxes(vh, -1, -2).conj()), np.broadcast_to(eye, vh.shape[:-2] + (k, k)), atol=tol)


def test_residuals_converged():
    x = jax.random.normal(jax.random.key(1), (7, 32, 128), jnp.float64)
    res, info = gesvda.residuals(x)
    assert res.shape == (7,) and info.shape == (7,)
    assert np.all(np.asarray(info) == 0)
    assert np.all(np.asarray(res) < 1e-10)
