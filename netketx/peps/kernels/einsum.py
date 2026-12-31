"""The contractions written with ``einsum``: any backend, shape and precision.

A site tensor has legs (up, left, right, down), a boundary tensor (left, right, bulk).
"""

from functools import partial

import jax
import jax.numpy as jnp

#: ``jnp.einsum`` whose single precision is that of the numbers. By default a GPU multiplies float32 with about
#: ten bits, which is far too little if the result is small against the terms that cancel in it.
contract = partial(jnp.einsum, optimize="optimal", precision="highest")


def wide(a):
    """``a`` in at least single precision, for sums and factorizations of half-precision tensors."""
    return a.astype(jnp.result_type(a.dtype, jnp.float32))


def unit_scale(a):
    """``a`` over its largest absolute value, and that value, which is 1 for a zero tensor.

    Squares of the entries then neither vanish nor overflow, whatever the scale of ``a``. The scale is a
    constant for derivatives: it cancels between the two results.
    """
    largest = jax.lax.stop_gradient(jnp.max(jnp.abs(a)))
    scale = jnp.where(largest > 0, largest, 1)
    return a / scale, scale


def available(chi, D, dtype):
    return True


def refines(dtype):
    """Whether a truncation takes a second pass. In half precision rounding hides what it gains."""
    return jnp.finfo(dtype).bits > 16


def move_right(left, top, sites, bottom):
    """``aib,axc,Pcipd,byd->Pxpy``: the environment left of a column, moved across it."""
    return contract("aib,axc,Pcipd,byd->Pxpy", left, top, sites, bottom)


def move_left(right, top, sites, bottom):
    """``xpy,axc,Pcipd,byd->Paib``: the environment right of a column, moved across it."""
    return contract("xpy,axc,Pcipd,byd->Paib", right, top, sites, bottom)


def block(carry, m, site):
    """``kal,abu,ulrd->kdbr``, which ``close`` and ``project`` share: XLA evaluates it once."""
    out = contract("kal,abu->klbu", carry, m)
    return contract("klbu,ulrd->kdbr", out, site)


def close(carry, m, site, behind):
    """``kal,abu,ulrd,brs->kds``: the sketch of one site of the compressed boundary."""
    return contract("kdbr,brs->kds", block(carry, m, site), behind)


def project(carry, m, site, Q):
    """``kal,abu,ulrd,kdq->qbr``: what is left of the row after the projection on ``Q``."""
    return contract("kdq,kdbr->qbr", Q.conj(), block(carry, m, site))


def sketch(m, behind, sites, vectors):
    """``abu,brs,Pulrd,ds->Pals``: the part of the row behind a cut times the test vectors."""
    out = contract("abu,brs->aurs", m, behind)
    out = contract("aurs,pulrd->pasld", out, sites)
    return contract("pasld,ds->pals", out, vectors)


def hole(site, left, top, right, bottom):
    """``aib,acu,cpe,bed->uipd``: a row without its ``site``. With two layers the other one stays."""
    left = contract("aib,acu->ibcu", left, top)
    right = contract("cpe,bed->cpbd", right, bottom)
    return contract("ibcu,cpbd->uipd", left, right)


def orthonormal(Y):
    """Orthonormal basis of the columns of ``Y``, by two Cholesky factorizations.

    The second one removes the rounding error of the first, so single precision suffices. The shift
    keeps a rank-deficient ``Y`` finite. That of the first is larger: with 5 instead of 100, one in 20000
    to 100000 samples of an 8x8 PEPS with ``chi = 48`` was not finite. It loses no accuracy, because the
    second factorization restores the norms. The shift of the second follows the number of columns, whose
    norms are at most 1 after the first. For a ``Y`` of nearly rank one the trace is then so small that a
    shift in proportion to it is lost in the rounding errors. A zero ``Y`` gives zero.
    """
    dtype, (Y, _) = Y.dtype, unit_scale(wide(Y))
    eps, one = jnp.finfo(Y.dtype).eps, jnp.eye(Y.shape[1], dtype=Y.dtype)
    for step in range(2):
        # A rounded Gram matrix is not positive: keep full precision if the default is TF32.
        gram = jnp.matmul(Y.conj().T, Y, precision="highest")
        if step == 0:
            trace = jnp.trace(gram).real
            shift = 100 * jnp.where(trace > 0, trace, 1)
        else:
            shift = 5 * len(gram)
        factor = jnp.linalg.cholesky(gram + shift * eps * one)
        # The inverse is small, and a product is faster than a solve with all rows of Y.
        inverse = jax.lax.linalg.triangular_solve(
            factor, one, left_side=False, lower=True, transpose_a=True, conjugate_a=True
        )
        Y = jnp.matmul(Y, inverse, precision="highest")
    return Y.astype(dtype)
