"""Contractions of one layer in a stack of three, written with ``einsum``.

The arrays of ``n`` samples are stored as follows, see ``purification``.

- ``m``, ``Q``: (n, a, p, b), a boundary tensor. ``p`` is the bond towards the bulk.
- ``right``: (n, s1, s2, b, r, v, k), the sketch of what is behind a cut. ``r`` is the bond of the layer
  and ``v`` the physical index that joins it to the next one; ``s1, s2`` are the bonds of the others.
- ``left``: (n, s1, s2, q, l, u, a), what is before a cut, in the same way.
- ``table[index]``: (n, p, l, u, r, v, d), the tensors of the layer.

``factors`` multiply the samples of ``right`` and ``left``. The results have the bonds in the order that the
next layer needs: ``order`` names the old bonds in the places of ``s1``, ``s2`` and the active one.
"""

from functools import partial

import jax.numpy as jnp

_einsum = partial(jnp.einsum, optimize="optimal")
_LETTERS = {"s1": "s", "s2": "t"}


def available(chi, D, dtype, legs):
    return True


def table_size(D):
    """Size of the bonds in a table."""
    return D


def _scaled(v, factors):
    return v * factors.reshape(-1, *(1,) * (v.ndim - 1)).astype(v.dtype)


def sketch(m, right, table, index, vectors, factors, order):
    """The sketch behind the layer: m, right, layer, vectors (d, k). ``order`` contains ``l``."""
    first, second, active = (_LETTERS.get(v, v) for v in order)
    legs = f"napb,nstbrvk,nplurvd,dk->n{first}{second}a{active}uk"
    return _einsum(legs, m, _scaled(right, factors), table[index], vectors)


def project(Q, left, table, index, m, factors, order):
    """What is before the cut behind the layer, projected on ``Q``. ``order`` contains ``r``."""
    first, second, active = (_LETTERS.get(v, v) for v in order)
    legs = f"nqdk,nstqlua,nplurvd,napb->n{first}{second}k{active}vb"
    return _einsum(legs, Q.conj(), _scaled(left, factors), table[index], m)


def close(left, m, table, index, right, left_factors, right_factors):
    """The sketch (n, q, d, k) of one tensor of the new boundary."""
    left, right = _scaled(left, left_factors), _scaled(right, right_factors)
    return _einsum("nstqlua,napb,nplurvd,nstbrvk->nqdk", left, m, table[index], right)
