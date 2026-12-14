"""The safe SVD: its factors and its derivative in forward and reverse mode."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from netketx.nn import svd, tensor_svd_truncated

jax.config.update("jax_enable_x64", True)

DTYPES = [jnp.float64, jnp.complex128]
SHAPES = [(4, 3), (3, 4), (4, 4)]


def random(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=shape)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        a = a + 1j * rng.normal(size=shape)
    return jnp.asarray(a, dtype)


def reference(a):
    return tuple(jnp.linalg.svd(a, full_matrices=False))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_factors(shape, dtype):
    a = random(shape, dtype)
    u, s, vh = svd(a)
    k = min(shape)
    assert u.shape == (shape[0], k) and s.shape == (k,) and vh.shape == (k, shape[1])
    np.testing.assert_allclose((u * s) @ vh, a, atol=1e-12)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(vh @ vh.conj().T, np.eye(k), atol=1e-12)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_derivative_matches_jax(shape, dtype):
    """Away from degeneracies the rule agrees with ``jax.numpy.linalg.svd``."""
    a, da = random(shape, dtype), random(shape, dtype, seed=1)
    out, tangent = jax.jvp(svd, (a,), (da,))
    expected_out, expected_tangent = jax.jvp(reference, (a,), (da,))
    for got, expected in zip(out + tangent, expected_out + expected_tangent):
        np.testing.assert_allclose(got, expected, atol=1e-9)

    cotangent = tuple(
        random(x.shape, x.dtype, seed=2 + i) for i, x in enumerate(expected_out)
    )
    (got,) = jax.vjp(svd, a)[1](cotangent)
    (expected,) = jax.vjp(reference, a)[1](cotangent)
    np.testing.assert_allclose(got, expected, atol=1e-9)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_of_truncation_matches_finite_differences(shape, dtype):
    a, weight = random(shape, dtype), random(shape, dtype, seed=1)

    def loss(a):
        u, s, vh = svd(a)
        return jnp.sum(weight * ((u[:, :2] * s[:2]) @ vh[:2])).real

    gradient = jax.grad(loss)(a)
    h = 1e-6
    for direction in (1, 1j) if jnp.issubdtype(dtype, jnp.complexfloating) else (1,):
        step = h * direction * random(shape, jnp.float64, seed=2)
        slope = (loss(a + step) - loss(a - step)) / 2
        # jax.grad returns the conjugate of the gradient of a real function.
        np.testing.assert_allclose(jnp.sum(gradient * step).real, slope, rtol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_through_checkpointed_scan(dtype):
    a = random((3, 2, 3), dtype)

    def loss(decompose, a):
        @jax.checkpoint
        def step(carry, site):
            two = jnp.einsum("mi,ijk->mjk", carry, site)
            u, s, vh = decompose(two.reshape(-1, two.shape[-1]))
            return s[:, None] * vh, u[0, 0].real

        return jax.lax.scan(step, jnp.eye(3, dtype=dtype), jnp.stack([a] * 3))[1].sum()

    np.testing.assert_allclose(
        jax.grad(loss, 1)(svd, a), jax.grad(loss, 1)(reference, a), atol=1e-9
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_vanishing_singular_values_stay_finite(dtype):
    """Zero padding gives exact zeros, which the safe inverse must absorb."""
    block, weight = random((3, 2), dtype), random((5, 4), dtype, seed=1)

    def loss(decompose, block):
        u, s, vh = decompose(jnp.pad(block, ((0, 2), (0, 2))))
        return jnp.sum(weight * ((u * s) @ vh)).real

    gradient = jax.grad(loss, 1)(svd, block)
    # The factors multiply back to the padded matrix, which is linear in block.
    np.testing.assert_allclose(gradient, weight[:3, :2], atol=1e-9)
    assert not np.isfinite(jax.grad(loss, 1)(reference, block)).all()


def test_tensor_svd_truncated_keeps_the_largest():
    a = random((2, 3, 3, 2), jnp.complex128)
    u, s, vh = tensor_svd_truncated(a, [0, 1], [2, 3], 4)
    assert u.shape == (2, 3, 4) and s.shape == (4,) and vh.shape == (4, 3, 2)
    expected = np.linalg.svd(np.asarray(a).reshape(6, 6), compute_uv=False)[:4]
    np.testing.assert_allclose(s, expected, atol=1e-12)
