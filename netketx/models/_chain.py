"""Chain contractions shared by the MPS, MPDO and string-bond models.

Each kernel contracts one chain for one configuration. ``contract`` adds the
batch axis with ``jax.vmap`` and ``contract_strings`` combines several chains.
Site tensors are looked up inside the scan, so memory stays at one environment
per sample rather than one tensor per sample and site.

The scan advances several sites per iteration and checkpoints each iteration.
Reverse mode then stores one environment per block instead of one per site and
recomputes inside the block. An open chain has vectors for environments and stores
all of them, which is a quarter faster.

Reverse mode through the scan is already the product of the environments to the
left and to the right of every site: its backward pass is the pass from the right.
Computing both explicitly takes the same products and holds more in memory. What
does cost time is the transpose of indexing, see ``pick``.

With ``log=True`` the environment is rescaled once per block and the result is
``log(value)`` as a complex number. Long chains then neither overflow nor
underflow, also in single precision.

``contract`` asks for full precision in all products. The default of a GPU for
single precision can be TF32, which keeps three digits.
"""

from functools import partial
from math import isqrt, prod
from operator import getitem

import jax
import jax.numpy as jnp
import numpy as np
from netket.jax import dtype_complex

MAX_BLOCK = 8
"""Sites per scan iteration: bounds the unrolled graph and the rescaling gap."""


def identity_offset(shape, n, dtype):
    """Copies of the n x n identity laid out in C order over ``shape``.

    This is the reference point the legacy parameters are stored relative to.
    It is the identity on the two bond axes only when they are the last two.
    """
    return jnp.asarray(np.resize(np.eye(n), shape), dtype=dtype)


def finish(value, lognorm, log):
    """Return the raw amplitude, or its complex logarithm in log mode."""
    if not log:
        return value
    return jnp.log(value.astype(dtype_complex(value.dtype))) + lognorm


@partial(jax.custom_jvp, nondiff_argnums=(1, 2))
def _pick(a, size, dtype, label):
    return a[label]


@_pick.defjvp
def _pick_jvp(size, dtype, primals, tangents):
    a, label = primals
    selected = jax.nn.one_hot(label, size, dtype=dtype)
    # The rule can be traced outside of ``contract``.
    return a[label], jnp.tensordot(selected, tangents[0], axes=1, precision="highest")


def pick(a, label):
    """``a[label]`` with the derivative of a product with a one-hot vector.

    The transpose of indexing adds into a zero array per sample. On a GPU this is
    slow, and for complex numbers a hundred times slower than the rest of a chain.
    The transpose of a product is a product. The derivative is linear and exact, so
    forward mode, reverse mode and higher derivatives all follow.
    """
    return _pick(a, a.shape[0], a.dtype, label)


def sweep(step, env, xs, log, *, remat=True):
    """Fold ``step(env, x)`` over the leading axis of ``xs``.

    Returns the final environment and, in log mode, the logarithm of the
    positive factor that was divided out of it. With ``remat`` reverse mode
    stores one environment per block, otherwise one per site.
    """
    length = jax.tree.leaves(xs)[0].shape[0]
    block = max(1, min(MAX_BLOCK, isqrt(length)))
    count = length // block
    # zeros_like keeps the varying axes of env, which shard_map/vmap scans require.
    lognorm = jnp.zeros_like(env, shape=(), dtype=jnp.finfo(env.dtype).dtype)

    def advance(env, xs):
        # A fully unrolled scan: straight-line code whose transpose writes one
        # cotangent per site, where indexing ``xs`` by hand would pad and add.
        return jax.lax.scan(lambda e, x: (step(e, x), None), env, xs, unroll=block)[0]

    def body(carry, xs):
        env, lognorm = carry
        env = advance(env, xs)
        if log:
            scale = jax.lax.stop_gradient(jnp.max(jnp.abs(env)))
            scale = jnp.where(scale > 0, scale, 1)
            env, lognorm = env / scale, lognorm + jnp.log(scale)
        return (env, lognorm), None

    body = jax.checkpoint(body) if remat else body
    blocks = jax.tree.map(
        lambda a: a[: count * block].reshape(count, block, *a.shape[1:]), xs
    )
    (env, lognorm), _ = jax.lax.scan(body, (env, lognorm), blocks)
    if length % block:
        env = advance(env, jax.tree.map(lambda a: a[count * block :], xs))
    return env, lognorm


def open_chain(tensors, s, *, log=False):
    """l[s_0] A_1[s_1] ... A_m[s_m] r[s_{m+1}] for one configuration ``s``.

    ``tensors`` is (left [d, D], middle [m, d, D, D], right [d, D]).
    """
    left, middle, right = tensors

    # For real vectors the transpose of indexing is as fast, and a Jacobian per sample
    # takes half the memory.
    select = pick if jnp.iscomplexobj(middle) else getitem

    def step(env, x):
        a, q = x
        # One product with the whole site tensor, then pick the physical
        # index: batched over samples this is a single matrix product.
        return select(jnp.tensordot(env, a, axes=(0, 1)), q)

    env, lognorm = sweep(step, select(left, s[0]), (middle, s[1:-1]), log, remat=False)
    return finish(env @ select(right, s[-1]), lognorm, log)


def closed_chain(tensors, s, *, log=False):
    """Tr(A_0[s_0] ... A_{L-1}[s_{L-1}]) with ``tensors`` [L, d, D, D]."""

    def step(env, x):
        a, q = x
        return env @ pick(a, q)

    # Start from the first site rather than from a constant identity.
    env, lognorm = sweep(step, pick(tensors[0], s[0]), (tensors[1:], s[1:]), log)
    return finish(jnp.trace(env), lognorm, log)


def open_chain_mixed(tensors, s, t, *, log=False, shared=None):
    """Open MPDO element between the row configuration ``s`` and column ``t``.

    ``tensors`` is (left [d, D, K], middle [m, d, D, D, K], right [d, D, K]).
    The two layers are contracted one after the other, which costs D^3 K per
    site rather than the D^4 of a transfer matrix.

    With ``shared`` a step multiplies with the site tensor in every state, which all
    samples share, and picks the state afterwards. This is d times the arithmetic of
    one matrix per sample, but on a GPU up to three times faster, because writing
    these matrices takes longer than the products. On a CPU it is slower for large D.
    The default follows the backend; both forms give the same values.
    """
    left, middle, right = tensors
    if shared is None:
        shared = jax.default_backend() != "cpu"

    def step(env, x):
        a, q, p = x
        if shared:
            tmp = pick(jnp.einsum("il,qijk->qjkl", env, a), q)
            return pick(jnp.einsum("jkl,plmk->pjm", tmp, a.conj()), p)
        tmp = jnp.einsum("il,ijk->jkl", env, pick(a, q))
        return jnp.einsum("jkl,lmk->jm", tmp, pick(a, p).conj())

    env = pick(left, s[0]) @ pick(left, t[0]).conj().T
    env, lognorm = sweep(step, env, (middle, s[1:-1], t[1:-1]), log)
    last = pick(right, s[-1]) @ pick(right, t[-1]).conj().T
    return finish(jnp.sum(env * last), lognorm, log)


def open_chain_mixed_bonds(tensors, s, t, *, log=False):
    """The element (H rho)(s, t) of an open MPDO for a nearest-neighbour ``H``.

    ``tensors`` is (chain, bonds): the tensors of ``open_chain_mixed`` and the terms
    [n - 1, d, d, d, d] of H, with the row labels before the column labels. One pass over
    the chain adds up sum_r H[s, r] rho(r, t) for all r, at the cost of less than 2 d
    elements of rho for any number of terms. Returns (value, element, lognorm), where
    the sum is value * exp(lognorm) and rho(s, t) is element * exp(lognorm).

    The environment holds 1 + d matrices. The first has no term to its left. Matrix
    1 + q is to be continued with the row label q on the next site: it contains the
    term on the bond to that site and, for q = s, all terms further to the left.
    """
    (left, middle, right), bonds = tensors
    # Keep the precision of the tensors: NetKet's operators are in double precision.
    dtype = dtype_complex(left.dtype) if jnp.iscomplexobj(bonds) else left.dtype
    bonds = jnp.asarray(bonds, dtype)

    def open_bond(identity, done, h, p, p_next):
        # identity [q, D, D] has the row label q on the site just added.
        started = jnp.tensordot(h[p, p_next], identity, axes=(0, 0))
        same = jax.nn.one_hot(p_next, len(started), dtype=started.dtype)
        started = started + same[:, None, None] * done
        return jnp.concatenate((pick(identity, p)[None], started))

    def step(env, x):
        a, h, p, p_next, column = x
        bra = pick(a, column).conj()
        identity = jnp.einsum("il,qijk->qjkl", env[0], a)
        done = jnp.einsum("qil,qijk->jkl", env[1:], a)
        layers = jnp.concatenate((identity, done[None]))
        layers = jnp.einsum("qjkl,lmk->qjm", layers, bra)
        return open_bond(layers[:-1], layers[-1], h, p, p_next)

    identity = (left @ pick(left, t[0]).conj().T).astype(dtype)
    env = open_bond(identity, 0, bonds[0], s[0], s[1])
    env, lognorm = sweep(step, env, (middle, bonds[1:], s[1:-1], s[2:], t[1:-1]), log)
    last = right @ pick(right, t[-1]).conj().T
    # The sum can vanish, so do not take its logarithm as ``finish`` does.
    return jnp.sum(env[1:] * last), jnp.sum(env[0] * pick(last, s[-1])), lognorm


def closed_chain_mixed(tensors, s, t, *, log=False):
    """Periodic MPDO element with ``tensors`` [L, d, D, D, K].

    A step is one product with a D^2 x D^2 transfer matrix. The d^2 matrices of a
    site do not depend on the configuration, so under ``vmap`` they are built once
    and the samples only select from them. One layer after the other is less
    arithmetic for D > 2 K, but was slower up to D = 6.
    """
    d, D = tensors.shape[1:3]

    def transfer(a, q, p):
        pairs = jnp.einsum("qijk,plmk->qpiljm", a, a.conj())
        # Labels can be stored in eight bits, too few for the joint label.
        label = q.astype(jnp.int32) * d + p
        return pick(pairs.reshape(d * d, D * D, D * D), label)

    def step(env, x):
        return env @ transfer(*x)

    env = transfer(tensors[0], s[0], t[0])
    env, lognorm = sweep(step, env, (tensors[1:], s[1:], t[1:]), log)
    return finish(jnp.trace(env), lognorm, log)


@jax.default_matmul_precision("highest")
def contract(kernel, tensors, *labels, log):
    """Apply a single-configuration kernel to labels of shape [batch, length]."""
    in_axes = (None,) + (0,) * len(labels)
    return jax.vmap(partial(kernel, log=log), in_axes)(tensors, *labels)


def contract_strings(kernel, tensors, *labels, log, batched=None):
    """Contract every string for every sample and combine the strings.

    ``tensors`` is either a list with one pytree per string or a single pytree
    whose leaves carry a leading string axis. Each entry of ``labels`` has
    shape [batch, strings, length]. Returns [batch]: the product over strings,
    or the sum of their logarithms in log mode.

    With ``batched`` the strings become one more batch axis of a single scan.
    That is what an accelerator wants, since its cost is the number of steps,
    and it is also the faster form on CPU for all but one case: a step of the
    open chain is a single plain matrix product only without a string axis,
    which pays off for a few long strings. The default picks accordingly;
    both forms give the same values.
    """
    if batched is None:
        strings, length = labels[0].shape[1:3]
        few_long_open_chains = kernel is open_chain and strings <= length
        batched = jax.default_backend() != "cpu" or not few_long_open_chains
    stacked = not isinstance(tensors, list)
    per_string = partial(contract, kernel, log=log)
    if batched:
        tensors = tensors if stacked else stack(tensors)
        values = jax.vmap(per_string)(tensors, *(x.swapaxes(0, 1) for x in labels))
        return values.sum(axis=0) if log else values.prod(axis=0)
    tensors = unstack(tensors) if stacked else tensors
    values = [per_string(t, *(x[:, i] for x in labels)) for i, t in enumerate(tensors)]
    return sum(values) if log else prod(values)


def stack(trees):
    """Stack matching pytrees along a new leading axis."""
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *trees)


def unstack(tree):
    """Split the leading axis of every leaf: the inverse of ``stack``."""
    leaves, treedef = jax.tree.flatten(tree)
    return [treedef.unflatten(row) for row in zip(*map(jnp.unstack, leaves))]


def diagonal_chain(tensors, s, *, log=False):
    """sum_i prod_n A_n[s_n, i]: an MPS of diagonal matrices, ``tensors`` [n, d, D]."""

    def step(env, x):
        a, q = x
        return env * pick(a, q)

    env, lognorm = sweep(step, pick(tensors[0], s[0]), (tensors[1:], s[1:]), log)
    return finish(env.sum(), lognorm, log)


def diagonal_chain_mixed(tensors, s, t, *, log=False):
    """Diagonal MPDO element summed over both bonds, ``tensors`` [n, d, D, K].

    The d^2 site matrices sum_k A[r, i, k] conj(A[c, l, k]) do not depend on
    the configuration, so under ``vmap`` they are built once per site and the
    samples only select from them.
    """

    def step(env, x):
        a, q, p = x
        pairs = jnp.einsum("rik,clk->rcil", a, a.conj())
        return env * pick(pick(pairs, q), p)

    env = pick(tensors[0], s[0]) @ pick(tensors[0], t[0]).conj().T
    env, lognorm = sweep(step, env, (tensors[1:], s[1:], t[1:]), log)
    return finish(env.sum(), lognorm, log)


def diagonal_chain_weighted(tensors, x, *, log=False):
    """Diagonal MPDO for sites in a mixture of local states.

    Shapes: tensors [n, d, D] and x [n, d, d]. Site j contributes the matrix
    sum_kl x_j[k, l] A_j[k, m] conj(A_j[l, n]); the result is the product of
    these matrices over the sites, summed over both bonds.
    """

    def site(a, x):
        return a.T @ x @ a.conj()

    def step(env, ax):
        return env * site(*ax)

    env = site(tensors[0], x[0])
    env, lognorm = sweep(step, env, (tensors[1:], x[1:]), log)
    return finish(env.sum(), lognorm, log)


def every_string(x, strings):
    """Repeat per-sample inputs [batch, ...] for strings that share them."""
    return jnp.broadcast_to(x[:, None], (x.shape[0], strings, *x.shape[1:]))


def concatenate(trees):
    """Concatenate matching pytrees along their leading (string) axis."""
    return jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *trees)
