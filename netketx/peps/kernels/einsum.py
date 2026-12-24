"""The contractions written with ``einsum``: any backend, shape and precision.

A site tensor has legs (up, left, right, down), a boundary tensor (left, right, bulk).
"""

import jax
import jax.numpy as jnp


def wide(a):
    """``a`` in at least single precision, for sums and factorizations of half-precision tensors."""
    return a.astype(jnp.result_type(a.dtype, jnp.float32))


def available(chi, D, dtype):
    return True


def move_right(left, top, sites, bottom):
    """``aib,axc,Pcipd,byd->Pxpy``: the environment left of a column, moved across it."""
    return jnp.einsum("aib,axc,Pcipd,byd->Pxpy", left, top, sites, bottom)


def move_left(right, top, sites, bottom):
    """``xpy,axc,Pcipd,byd->Paib``: the environment right of a column, moved across it."""
    return jnp.einsum("xpy,axc,Pcipd,byd->Paib", right, top, sites, bottom)


def _block(carry, m, site):
    # ``close`` and ``project`` share it: XLA evaluates it once.
    block = jnp.einsum("kal,abu->klbu", carry, m)
    return jnp.einsum("klbu,ulrd->kdbr", block, site)


def close(carry, m, site, behind):
    """``kal,abu,ulrd,brs->kds``: the sketch of one site of the compressed boundary."""
    return jnp.einsum("kdbr,brs->kds", _block(carry, m, site), behind)


def project(carry, m, site, Q):
    """``kal,abu,ulrd,kdq->qbr``: what is left of the row after the projection on ``Q``."""
    return jnp.einsum("kdq,kdbr->qbr", Q.conj(), _block(carry, m, site))


def sketch(m, behind, sites, vectors):
    """``abu,brs,Pulrd,ds->Pals``: the part of the row behind a cut times the test vectors."""
    out = jnp.einsum("abu,brs->aurs", m, behind)
    out = jnp.einsum("aurs,pulrd->pasld", out, sites)
    return jnp.einsum("pasld,ds->pals", out, vectors)


def hole(left, top, right, bottom):
    """``aib,acu,cpe,bed->uipd``: a row without one of its sites."""
    left = jnp.einsum("aib,acu->ibcu", left, top)
    right = jnp.einsum("cpe,bed->cpbd", right, bottom)
    return jnp.einsum("ibcu,cpbd->uipd", left, right)


def orthonormal(Y):
    """Orthonormal basis of the columns of ``Y``, by two Cholesky factorizations.

    The second one removes the rounding error of the first, so single precision suffices. The shift
    keeps a rank-deficient ``Y`` finite. That of the first is larger: with 5 instead of 100, one in 20000
    to 100000 samples of an 8x8 PEPS with ``chi = 48`` was not finite. It loses no accuracy, because the
    second factorization restores the norms.
    """
    dtype, Y = Y.dtype, wide(Y)
    for multiple in (100, 5):
        # A rounded Gram matrix is not positive: keep full precision if the default is TF32.
        gram = jnp.matmul(Y.conj().T, Y, precision="highest")
        shift = multiple * jnp.finfo(Y.dtype).eps * jnp.trace(gram).real
        one = jnp.eye(len(gram), dtype=Y.dtype)
        factor = jnp.linalg.cholesky(gram + shift * one)
        # The inverse is small, and a product is faster than a solve with all rows of Y.
        inverse = jax.lax.linalg.triangular_solve(
            factor, one, left_side=False, lower=True, transpose_a=True, conjugate_a=True
        )
        Y = jnp.matmul(Y, inverse, precision="highest")
    return Y.astype(dtype)
