"""The gesvda FFI call against LAPACK; skipped without CUDA or the built library."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples import gesvda

jax.config.update("jax_enable_x64", True)
pytestmark = pytest.mark.skipif(
    jax.default_backend() != "gpu" or not gesvda.LIBRARY.exists(),
    reason="needs a CUDA device and libgesvda_ffi.so",
)

# float32 gesvda diagonalises A†A in single precision: singular values stay
# accurate, but the vectors of clustered singular values rotate within their
# cluster, so a Gaussian matrix is reconstructed to about 1e-3 only.
TOLERANCES = {jnp.float64: (1e-10, 1e-8), jnp.float32: (5e-3, 1e-3)}
"""Per dtype: reconstruction and orthogonality, then singular values."""


@pytest.mark.parametrize("shape", [(5, 32, 128), (3, 128, 32), (18, 54), (4, 2, 8, 16)])
@pytest.mark.parametrize("dtype", TOLERANCES)
def test_matches_lapack(shape, dtype):
    x = jax.random.normal(jax.random.key(0), shape, dtype)
    u, s, vh = jax.jit(gesvda.svd)(x)
    tolerance, value_tolerance = TOLERANCES[dtype]
    *lead, r, c = shape
    k = min(r, c)
    assert (u.shape, s.shape, vh.shape) == ((*lead, r, k), (*lead, k), (*lead, k, c))
    np.testing.assert_allclose((u * s[..., None, :]) @ vh, x, atol=tolerance)
    exact = np.linalg.svd(np.asarray(x, np.float64), compute_uv=False)
    np.testing.assert_allclose(s, exact, rtol=value_tolerance)
    eye = np.broadcast_to(np.eye(k), (*lead, k, k))
    np.testing.assert_allclose(jnp.swapaxes(u, -1, -2) @ u, eye, atol=tolerance)
    np.testing.assert_allclose(vh @ jnp.swapaxes(vh, -1, -2), eye, atol=tolerance)


def test_residuals_converged():
    x = jax.random.normal(jax.random.key(1), (7, 32, 128), jnp.float64)
    residual, info = gesvda.residuals(x)
    assert residual.shape == info.shape == (7,)
    assert np.all(np.asarray(info) == 0)
    assert np.all(np.asarray(residual) < 1e-10)
