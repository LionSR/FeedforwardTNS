"""The safe SVD: its factors and its derivative in forward and reverse mode."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from netketx.nn import (
    STORE_FACTORS,
    svd,
    svd_eigh,
    tensor_svd_truncated,
    tensor_svd_truncated_eigh,
)

jax.config.update("jax_enable_x64", True)

DTYPES = [jnp.float64, jnp.complex128]
SHAPES = [(4, 3), (3, 4), (4, 4)]
DECOMPOSITIONS = [svd, svd_eigh]


def random(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=shape)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        a = a + 1j * rng.normal(size=shape)
    return jnp.asarray(a, dtype)


def reference(a):
    return tuple(jnp.linalg.svd(a, full_matrices=False))


@pytest.mark.parametrize("decompose", DECOMPOSITIONS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_factors(decompose, shape, dtype):
    a = random(shape, dtype)
    u, s, vh = decompose(a)
    k = min(shape)
    assert u.shape == (shape[0], k)
    assert s.shape == (k,)
    assert vh.shape == (k, shape[1])
    np.testing.assert_allclose(s, reference(a)[1], atol=1e-12)
    np.testing.assert_allclose((u * s) @ vh, a, atol=1e-12)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(vh @ vh.conj().T, np.eye(k), atol=1e-12)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_derivative_matches_jax(shape, dtype):
    """Away from degeneracies the rule agrees with ``jax.numpy.linalg.svd``.

    Only for the decomposition that returns the same vectors: the phases of
    the singular vectors differ between LAPACK and the Gram matrix.
    """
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


@pytest.mark.parametrize("decompose", DECOMPOSITIONS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_of_truncation_matches_finite_differences(decompose, shape, dtype):
    a, weight = random(shape, dtype), random(shape, dtype, seed=1)

    def loss(a):
        u, s, vh = decompose(a)
        return jnp.sum(weight * ((u[:, :2] * s[:2]) @ vh[:2])).real

    gradient = jax.grad(loss)(a)
    h = 1e-6
    for direction in (1, 1j) if jnp.issubdtype(dtype, jnp.complexfloating) else (1,):
        step = h * direction * random(shape, jnp.float64, seed=2)
        slope = (loss(a + step) - loss(a - step)) / 2
        # jax.grad returns the conjugate of the gradient of a real function.
        np.testing.assert_allclose(jnp.sum(gradient * step).real, slope, rtol=1e-6)


@pytest.mark.parametrize("decompose", DECOMPOSITIONS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_gradient_through_checkpointed_scan(decompose, dtype):
    a = random((3, 2, 3), dtype)

    def loss(decompose, a):
        @partial(jax.checkpoint, policy=STORE_FACTORS)
        def step(carry, site):
            two = jnp.einsum("mi,ijk->mjk", carry, site)
            _u, s, vh = decompose(two.reshape(-1, two.shape[-1]))
            # Singular values do not depend on the phases of the vectors.
            return s[:, None] * vh, s[0] / s[-1]

        return jax.lax.scan(step, jnp.eye(3, dtype=dtype), jnp.stack([a] * 3))[1].sum()

    np.testing.assert_allclose(
        jax.grad(loss, 1)(decompose, a), jax.grad(loss, 1)(reference, a), rtol=1e-8
    )


@pytest.mark.parametrize("decompose", DECOMPOSITIONS)
@pytest.mark.parametrize(
    "padding", [((0, 2), (0, 2)), ((0, 1), (0, 0)), ((0, 0), (0, 2))]
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_vanishing_singular_values(decompose, padding, dtype):
    """Zero padding gives exact zeros, which the safe inverse must absorb.

    The padded matrices are rank deficient: rectangular, square (3 x 3 of
    rank 2) and with fewer rows than columns.
    """
    block = random((2, 3) if padding[0] == (0, 1) else (3, 2), dtype)
    padded = jnp.pad(block, padding).shape
    weight = random(padded, dtype, seed=1)

    def loss(decompose, block):
        u, s, vh = decompose(jnp.pad(block, padding))
        return jnp.sum(weight * ((u * s) @ vh)).real

    gradient = jax.grad(loss, 1)(decompose, block)
    # The factors multiply back to the padded matrix, which is linear in block.
    expected = weight[: block.shape[0], : block.shape[1]]
    np.testing.assert_allclose(gradient, expected, atol=1e-9)


@pytest.mark.parametrize("truncated", [tensor_svd_truncated, tensor_svd_truncated_eigh])
def test_tensor_svd_truncated_keeps_the_largest(truncated):
    a = random((2, 3, 3, 2), jnp.complex128)
    u, s, vh = truncated(a, [0, 1], [2, 3], 4)
    assert u.shape == (2, 3, 4)
    assert s.shape == (4,)
    assert vh.shape == (4, 3, 2)
    expected = np.linalg.svd(np.asarray(a).reshape(6, 6), compute_uv=False)[:4]
    np.testing.assert_allclose(s, expected, atol=1e-12)
