"""Centering without a mean, as the solvers of stochastic reconfiguration use it."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from netketx.driver._contrasts import Contrasts


@pytest.mark.parametrize("weighted", [False, True])
def test_contrasts_give_the_covariance(weighted):
    rng = np.random.default_rng(0)
    x = jnp.array(rng.normal(size=(9, 4)) + 1j * rng.normal(size=(9, 4)))
    p = rng.random(9) if weighted else np.ones(9)
    p[2] = 0 if weighted else 1
    p = jnp.array(p / p.sum())
    contrasts = Contrasts(jnp.linalg.norm(x, axis=1), p if weighted else None)
    centered = jnp.sqrt(p)[:, None] * (x - p @ x)
    np.testing.assert_allclose(
        contrasts(x).conj().T @ contrasts(x), centered.conj().T @ centered, atol=1e-12
    )
    np.testing.assert_allclose(
        contrasts.congruence(x @ x.conj().T),
        contrasts(x) @ contrasts(x).conj().T,
        atol=1e-12,
    )
    y = jnp.array(rng.normal(size=8))
    np.testing.assert_allclose(contrasts.transpose(y) @ x, y @ contrasts(x), atol=1e-12)
    np.testing.assert_allclose(contrasts.transpose(y).sum(), 0, atol=1e-12)


@pytest.mark.parametrize("size", [1, 1e8, 1e15])
@jax.default_matmul_precision(
    "highest"
)  # as in the solvers: a GPU rounds more by default
def test_a_huge_row_keeps_the_others(size):
    """In single precision, next to a row of any size, for minSR and the kernel of the samples."""
    x = jax.random.normal(jax.random.key(0), (16, 40), jnp.float32)
    contrasts = Contrasts(jnp.linalg.norm(x.at[5].multiply(size), axis=1))
    found = contrasts(x.at[5].multiply(size))[:-1]
    kernel = x.at[5].multiply(size) @ x.at[5].multiply(size).T
    others = jnp.delete(x, 5, axis=0)
    centered = (others - others.mean(0)) / 4
    if size > 1:
        np.testing.assert_allclose(found.T @ found, centered.T @ centered, atol=1e-5)
    np.testing.assert_allclose(
        contrasts.congruence(kernel)[:-1, :-1], found @ found.T, atol=1e-5
    )
