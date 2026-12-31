"""Steps of a PEPS evaluation stay finite for tensors of any scale, and for zero."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from netketx.peps.boundary import normalize
from netketx.peps.kernels.two_layers import orthonormal


@pytest.mark.parametrize("step", [lambda a: normalize(a)[0], orthonormal])
@pytest.mark.parametrize("scale", [0, 1e-30, 1e30])
def test_any_scale(step, scale):
    a = jax.random.normal(jax.random.key(0), (12, 4), jnp.float32)
    value, pull = jax.vjp(step, scale * a)
    expected, pull_expected = jax.vjp(step, a)
    assert jnp.isfinite(pull(expected)[0]).all()
    if scale:
        np.testing.assert_allclose(value, expected, atol=1e-5)
        weights = jax.random.normal(jax.random.key(1), a.shape, a.dtype)
        np.testing.assert_allclose(
            pull(weights)[0] * scale, pull_expected(weights)[0], atol=1e-4
        )
    else:
        np.testing.assert_array_equal(value, 0)
