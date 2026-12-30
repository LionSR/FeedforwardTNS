"""Fused GPU kernels for the two contractions that take the time, called with ``jax-triton``.

A sweep is a long sequence of products of one vector with one small matrix. XLA starts several kernels for
each, which takes far longer than the products. ``sweep`` runs all moves of a sample in one program. The
kernel of the reconfiguration is a sum of products of two Gram matrices over the sites. XLA writes these
matrices to memory for every site; ``overlaps`` sums a tile of them on the chip.

Triton has no complex numbers. ``sweep`` takes a complex matrix as a real one of twice the size, which costs
the same number of multiplications. ``overlaps`` computes the real and the imaginary part of its result from
products of the real and the imaginary parts of the factors.

The other functions are those of ``kernels.einsum``. Install the extra ``triton`` to get this module.
"""

import jax
import jax.numpy as jnp
import numpy as np

from netketx._triton import triton_call

from .einsum import log_amplitude, tables

try:
    import jax_triton
    import triton
    import triton.language as tl
except ImportError:
    jax_triton = None

__all__ = ["available", "log_amplitude", "overlaps", "sweep", "tables"]

#: The largest size of a real matrix.
MAX_BOND = 64


def available(D, dtype, closed):
    """The kernels take open chains."""
    size = 2 * D if jnp.issubdtype(dtype, jnp.complexfloating) else D
    return (
        jax_triton is not None
        and jax.default_backend() == "gpu"
        and dtype in (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
        and size <= MAX_BOND
        and not closed
    )


if jax_triton is not None:

    @triton.jit
    def _matrix(
        tensors,
        position,
        state,
        STATES: tl.constexpr,
        D: tl.constexpr,
        PAD: tl.constexpr,
    ):
        """The matrix (PAD, PAD) of a site of one chain, with zeros beyond ``D``."""
        a = tl.arange(0, PAD)
        start = tensors + (position * STATES + state) * D * D
        inside = (a[:, None] < D) & (a[None, :] < D)
        return tl.load(start + a[:, None] * D + a[None, :], mask=inside, other=0.0)

    @triton.jit
    def _rescaled(vector):
        scale = tl.max(tl.abs(vector), axis=0)
        return vector / tl.where(scale > 0, scale, 1.0)

    @triton.jit
    def _before(vector, matrix):
        return tl.sum(vector[:, None] * matrix, axis=0)

    @triton.jit
    def _behind(matrix, vector):
        return tl.sum(matrix * vector[None, :], axis=1)

    @triton.jit
    def _magnitude(left, right, HALF: tl.constexpr, PAD: tl.constexpr):
        """The absolute value of the product, for ``HALF > 0`` of two vectors of ``_real_matrices``."""
        value = tl.sum(left * right, axis=0)
        if HALF > 0:
            # The imaginary part takes the real part of one vector and the imaginary part of the other.
            a = tl.arange(0, PAD)
            row = a[:, None]
            column = a[None, :]
            above = (row < HALF) & (column == row + HALF)
            below = (column < HALF) & (row == column + HALF)
            turn = tl.where(above, -1.0, 0.0) + tl.where(below, 1.0, 0.0)
            imaginary = tl.sum(_before(left, turn.to(left.dtype)) * right, axis=0)
            # In single precision the squares of small numbers would vanish.
            value = value.to(tl.float64)
            imaginary = imaginary.to(tl.float64)
            return tl.sqrt(value * value + imaginary * imaginary)
        return tl.abs(value)

    @triton.jit
    def _sweep_kernel(
        tensors, paths, moves, slots, before, uniforms, proposals, states, accepted, cuts,
        CHAINS: tl.constexpr, LENGTH: tl.constexpr, STATES: tl.constexpr, SECOND: tl.constexpr,
        D: tl.constexpr, PAD: tl.constexpr, SITES: tl.constexpr, SITES_PAD: tl.constexpr,
        MOVES: tl.constexpr, SLOTS: tl.constexpr, HALF: tl.constexpr,
    ):  # fmt: skip
        """``einsum.sweep`` for one sample. ``cuts`` is memory for the partial products."""
        CUTS: tl.constexpr = LENGTH + 1
        CHAIN: tl.constexpr = LENGTH * STATES * D * D
        sample = tl.program_id(0)
        before = before + sample * SITES
        states = states + sample * SITES
        uniforms = uniforms + sample * MOVES
        proposals = proposals + sample * MOVES
        cuts = cuts + sample * CHAINS * CUTS * D
        n = tl.arange(0, SITES_PAD)
        tl.store(
            states + n, tl.load(before + n, mask=n < SITES, other=0), mask=n < SITES
        )
        # Every thread has to see what the others wrote before it reads.
        tl.debug_barrier()

        a = tl.arange(0, PAD)
        inside = a < D
        end = tl.where(a == 0, 1.0, 0.0).to(tensors.dtype.element_ty)
        for chain in range(CHAINS):
            right = end
            tl.store(cuts + (chain * CUTS + LENGTH) * D + a, right, mask=inside)
            for k in range(LENGTH - 1):
                p = LENGTH - 1 - k
                # The state at an empty position is irrelevant.
                site = tl.load(paths + chain * LENGTH + p)
                state = tl.load(states + tl.where(site < 0, 0, site))
                matrix = _matrix(tensors + chain * CHAIN, p, state, STATES, D, PAD)
                right = _rescaled(_behind(matrix, right))
                tl.store(cuts + (chain * CUTS + p) * D + a, right, mask=inside)
            tl.store(cuts + chain * CUTS * D + a, end, mask=inside)
        tl.debug_barrier()

        count = 0
        for m in range(MOVES):
            i = tl.load(moves + 2 * m)
            j = tl.load(moves + 2 * m + 1)
            old_i = tl.load(states + i)
            old_j = tl.load(states + j)
            proposal = tl.load(proposals + m)
            # See ``einsum.propose``.
            u = old_i // SECOND
            v = old_i % SECOND
            x = old_j // SECOND
            y = old_j % SECOND
            new_i = tl.where(proposal != 2, x, u) * SECOND + tl.where(
                proposal != 1, y, v
            )
            new_j = tl.where(proposal != 2, u, x) * SECOND + tl.where(
                proposal != 1, v, y
            )
            new_i = tl.where(i == j, (old_i + proposal) % STATES, new_i)
            new_j = tl.where(i == j, new_i, new_j)
            differs = (new_i != old_i) | (new_j != old_j)
            ratio = 1.0
            for q in range(SLOTS):
                slot = slots + (m * SLOTS + q) * 6
                chain = tl.load(slot)
                if chain >= 0:
                    first = tl.load(slot + 1)
                    last = tl.load(slot + 2)
                    which = tl.load(slot + 3)
                    valid_left = tl.load(slot + 4)
                    valid_right = tl.load(slot + 5)
                    here = cuts + chain * CUTS * D
                    path = paths + chain * LENGTH
                    sites = tensors + chain * CHAIN
                    left = tl.load(here + valid_left * D + a, mask=inside, other=0.0)
                    for p in range(valid_left, first):
                        state = tl.load(states + tl.load(path + p))
                        matrix = _matrix(sites, p, state, STATES, D, PAD)
                        left = _rescaled(_before(left, matrix))
                        tl.store(here + (p + 1) * D + a, left, mask=inside)
                    right = tl.load(here + valid_right * D + a, mask=inside, other=0.0)
                    for k in range(valid_right - last - 1):
                        p = valid_right - 1 - k
                        state = tl.load(states + tl.load(path + p))
                        matrix = _matrix(sites, p, state, STATES, D, PAD)
                        right = _rescaled(_behind(matrix, right))
                        tl.store(here + p * D + a, right, mask=inside)
                    if differs:
                        # Both amplitudes of the ratio, in the same units.
                        old = tl.where(which == 0, old_i, old_j)
                        new = tl.where(which == 0, new_i, new_j)
                        old_left = _before(
                            left, _matrix(sites, first, old, STATES, D, PAD)
                        )
                        new_left = _before(
                            left, _matrix(sites, first, new, STATES, D, PAD)
                        )
                        old_right = right
                        new_right = right
                        if last > first:
                            for p in range(first + 1, last):
                                state = tl.load(states + tl.load(path + p))
                                matrix = _matrix(sites, p, state, STATES, D, PAD)
                                old_left = _before(old_left, matrix)
                                new_left = _before(new_left, matrix)
                                scale = tl.max(
                                    tl.abs(old_left) + tl.abs(new_left), axis=0
                                )
                                scale = tl.where(scale > 0, scale, 1.0)
                                old_left = old_left / scale
                                new_left = new_left / scale
                            old = tl.where(which == 0, old_j, old_i)
                            new = tl.where(which == 0, new_j, new_i)
                            old_right = _behind(
                                _matrix(sites, last, old, STATES, D, PAD), right
                            )
                            new_right = _behind(
                                _matrix(sites, last, new, STATES, D, PAD), right
                            )
                        change = _magnitude(new_left, new_right, HALF, PAD)
                        change = change / _magnitude(old_left, old_right, HALF, PAD)
                        ratio = ratio * change.to(tl.float32)
            if differs & (tl.load(uniforms + m) < ratio):
                tl.store(states + i, new_i)
                tl.store(states + j, new_j)
                count += 1
            tl.debug_barrier()
        tl.store(accepted + sample, count)

    @triton.jit
    def _gram(
        vectors, at_i, at_j, mask_i, mask_j,
        IMAGINARY: tl.constexpr, PRECISION: tl.constexpr,
    ):  # fmt: skip
        """Real and imaginary part of a tile of ``einsum._gram``, see ``_overlaps_kernel``.

        For real factors the second value has no meaning.
        """
        a = tl.load(vectors + at_i, mask=mask_i, other=0.0)
        b = tl.trans(tl.load(vectors + at_j, mask=mask_j, other=0.0))
        real = tl.dot(a, b, input_precision=PRECISION)
        if IMAGINARY > 0:
            vectors = vectors + IMAGINARY
            c = tl.load(vectors + at_i, mask=mask_i, other=0.0)
            d = tl.trans(tl.load(vectors + at_j, mask=mask_j, other=0.0))
            real += tl.dot(c, d, input_precision=PRECISION)
            imaginary = tl.dot(c, b, input_precision=PRECISION)
            imaginary -= tl.dot(a, d, input_precision=PRECISION)
            return real, imaginary
        return real, real

    @triton.jit
    def _overlaps_kernel(
        left, right, states, out,
        X: tl.constexpr, N: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, TILE: tl.constexpr,
        TILES: tl.constexpr, IMAGINARY: tl.constexpr, PRECISION: tl.constexpr,
    ):  # fmt: skip
        """A tile of ``einsum.overlaps`` and its mirror image.

        ``IMAGINARY`` is the distance from the real to the imaginary parts of ``left`` and ``right``, or 0
        for real factors. The imaginary part of the result follows its real part.
        """
        # Every pair of tiles once: the second one follows the first by at most half of all tiles.
        row = tl.program_id(0)
        column = (row + tl.program_id(1)) % TILES
        t = tl.arange(0, TILE)
        i = row * TILE + t
        j = column * TILE + t
        d = tl.arange(0, PAD)
        at_i = i[:, None] * D + d[None, :]
        at_j = j[:, None] * D + d[None, :]
        mask_i = (i[:, None] < N) & (d[None, :] < D)
        mask_j = (j[:, None] < N) & (d[None, :] < D)
        total = tl.zeros((TILE, TILE), dtype=tl.float64)
        total_imaginary = tl.zeros((TILE, TILE), dtype=tl.float64)
        for x in range(X):
            site = x * N * D
            l, l_imaginary = _gram(
                left + site, at_i, at_j, mask_i, mask_j, IMAGINARY, PRECISION
            )
            r, r_imaginary = _gram(
                right + site, at_i, at_j, mask_i, mask_j, IMAGINARY, PRECISION
            )
            same = (
                tl.load(states + x * N + i, mask=i < N, other=0)[:, None]
                == tl.load(states + x * N + j, mask=j < N, other=0)[None, :]
            )
            product = l * r
            if IMAGINARY > 0:
                product -= l_imaginary * r_imaginary
                cross = l * r_imaginary + l_imaginary * r
                total_imaginary += tl.where(same, cross, 0.0).to(tl.float64)
            total += tl.where(same, product, 0.0).to(tl.float64)
        mask = (i[:, None] < N) & (j[None, :] < N)
        here = i[:, None] * N + j[None, :]
        mirrored = j[None, :] * N + i[:, None]
        tl.store(out + here, total, mask=mask)
        tl.store(out + mirrored, total, mask=mask)
        if IMAGINARY > 0:
            tl.store(out + N * N + here, total_imaginary, mask=mask)
            tl.store(out + N * N + mirrored, -total_imaginary, mask=mask)


def _power_of_two(n, least=1):
    return max(least, 1 << (n - 1).bit_length())


def _real_matrices(tensors):
    """Complex matrices ``A`` as ``[[Re A, Im A], [-Im A, Re A]]``.

    A row vector ``l`` then is ``(Re l, Im l)`` and a column vector ``r`` is ``(Re r, -Im r)``, so that their
    product is ``Re(l r)``.
    """
    re, im = tensors.real, tensors.imag
    return jnp.block([[re, im], [-im, re]])


def sweep(chains, plan, states, uniforms, proposals, sizes):
    """``einsum.sweep`` in one program per sample."""
    tensors = chains.tensors
    is_complex = jnp.iscomplexobj(tensors)
    if is_complex:
        tensors = _real_matrices(tensors)
    count, length, d, D = tensors.shape[:4]
    samples, sites = states.shape
    slots = plan.chain, plan.first, plan.last, plan.which, plan.left, plan.right
    arguments = [
        tensors,
        jnp.asarray(np.array(chains.paths, np.int32)),
        jnp.asarray(plan.moves),
        jnp.asarray(np.stack(slots, axis=-1)),
        states.astype(jnp.int32),
        uniforms.T.astype(jnp.float32),
        proposals.T.astype(jnp.int32),
    ]
    out = (
        jax.ShapeDtypeStruct(states.shape, jnp.int32),
        jax.ShapeDtypeStruct((samples,), jnp.int32),
        jax.ShapeDtypeStruct((samples, count, length + 1, D), tensors.dtype),
    )
    new, accepted, _ = triton_call(
        _sweep_kernel, arguments, out, (samples,), 1,
        CHAINS=count, LENGTH=length, STATES=d, SECOND=sizes[1], D=D, PAD=_power_of_two(D),
        SITES=sites, SITES_PAD=_power_of_two(sites), MOVES=len(plan.moves),
        SLOTS=plan.chain.shape[1], HALF=D // 2 if is_complex else 0,
    )  # fmt: skip
    return new.astype(states.dtype), accepted


def overlaps(left, right, states):
    """``einsum.overlaps`` in tiles."""
    sites, n, D = left.shape
    is_complex = jnp.iscomplexobj(left)
    if is_complex:
        left, right = (jnp.stack([a.real, a.imag]) for a in (left, right))
    # Larger tiles do not fit into the shared memory, which holds all vectors of a tile.
    tile = 64 if left.dtype == jnp.float32 else 32
    if (2 * D if is_complex else D) > MAX_BOND // 2:
        tile //= 2
    tiles = -(-n // tile)
    precision = "tf32x3" if "NVIDIA" in jax.devices()[0].device_kind else "ieee"
    out = triton_call(
        _overlaps_kernel, (left, right, states.astype(jnp.int32)),
        jax.ShapeDtypeStruct((2, n, n) if is_complex else (n, n), jnp.float64),
        (tiles, tiles // 2 + 1), 4,
        X=sites, N=n, D=D, PAD=_power_of_two(D, 16), TILE=tile, TILES=tiles,
        IMAGINARY=sites * n * D if is_complex else 0, PRECISION=precision,
    )  # fmt: skip
    return jax.lax.complex(out[0], out[1]) if is_complex else out
