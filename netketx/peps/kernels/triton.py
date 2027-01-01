"""Fused GPU kernels for the contractions of a PEPS, written in Triton and called with ``jax-triton``.

Every contraction here is a ladder of four tensors: an environment, a tensor of the boundary above, a site
tensor and a tensor of the boundary below. XLA calls one matrix product after the other, and writes and
reads every intermediate in GPU memory, which takes most of the time. A kernel below does the whole ladder
for a tile of the result, so the intermediates never leave the chip.

The functions are those of ``kernels.einsum``. Install the extra
``triton`` to get them.
"""

from functools import partial

import jax
import jax.numpy as jnp

from netketx._triton import triton_call

from . import einsum
from .einsum import block, refines  # noqa: F401 (part of the interface)

try:
    import jax_triton
    import triton
    import triton.language as tl
except ImportError:
    jax_triton = None


def available(chi, D, dtype):
    """The kernels take real half precision, and tiles of 8 in every bond."""
    return (
        jax_triton is not None
        and jax.default_backend() == "gpu"
        and dtype == jnp.float16
        and D == 8
        and chi >= 8
        and chi % 8 == 0
    )


if jax_triton is not None:

    @triton.jit
    def _move_kernel(
        env, top, site, bottom, out,
        CHI: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, Y1: tl.constexpr, Y2: tl.constexpr,
        X: tl.constexpr, B: tl.constexpr,
        EA: tl.constexpr, EI: tl.constexpr, EB: tl.constexpr,
        TA: tl.constexpr, TX: tl.constexpr, TC: tl.constexpr,
        SC: tl.constexpr, SI: tl.constexpr, SP: tl.constexpr, SD: tl.constexpr,
        BB: tl.constexpr, BY: tl.constexpr, BD: tl.constexpr,
        OX: tl.constexpr, OP: tl.constexpr, OY: tl.constexpr, STATES: tl.constexpr, SITES: tl.constexpr, JOINT: tl.constexpr,
    ):  # fmt: skip
        """aib, axc, cipd, byd -> xpy. Constants named EA etc. are the strides of the legs.

        A program does ``JOINT`` states of the site, which share the product of the first two tensors.
        """
        sample = tl.program_id(0)
        state = tl.program_id(1) * JOINT
        DD: tl.constexpr = D * D
        env = env + sample * CHI * CHI * D
        top = top + sample * CHI * CHI * D
        bottom = bottom + sample * CHI * CHI * D
        site = site + (sample % SITES * STATES + state) * DD * DD
        out = out + (sample * STATES + state) * CHI * CHI * D
        a = tl.arange(0, PAD)
        xc = tl.arange(0, X * D)
        x = tl.program_id(2) * X + xc // D
        c = xc % D
        ib = tl.arange(0, D * B)
        ci = tl.arange(0, DD)
        first = ci // D
        second = ci % D
        rows = x[:, None] < CHI
        upper = tl.load(
            top + a[None, :] * TA + x[:, None] * TX + c[:, None] * TC,
            mask=rows & (a[None, :] < CHI), other=0.0,
        )  # fmt: skip
        middle = tl.load(
            site + first[:, None] * SC + second[:, None] * SI + first[None, :] * SP + second[None, :] * SD
        )  # fmt: skip
        y = tl.arange(0, Y1)
        total = tl.zeros((X * D, Y1), dtype=tl.float32)
        if JOINT > 1:
            other = tl.load(
                site + DD * DD + first[:, None] * SC + second[:, None] * SI + first[None, :] * SP + second[None, :] * SD
            )  # fmt: skip
            more = tl.zeros((X * D, Y1), dtype=tl.float32)
        if Y2 > 0:
            y2 = Y1 + tl.arange(0, Y2)
            total2 = tl.zeros((X * D, Y2), dtype=tl.float32)
            more2 = tl.zeros((X * D, Y2), dtype=tl.float32)
        for k in range(CHI // B):
            b = k * B + ib % B
            i = ib // B
            t = tl.dot(
                upper,
                tl.load(env + a[:, None] * EA + i[None, :] * EI + b[None, :] * EB, mask=a[:, None] < CHI, other=0.0),
            ).to(tl.float16)  # fmt: skip
            t = tl.reshape(
                tl.permute(tl.reshape(t, (X, D, D, B)), (0, 3, 1, 2)), (X * B, DD)
            )
            shared = t
            lower = bottom + b[:, None] * BB + i[:, None] * BD
            lower1 = tl.load(lower + y[None, :] * BY)
            if Y2 > 0:
                lower2 = tl.load(lower + y2[None, :] * BY)
            t = tl.dot(shared, middle).to(tl.float16)
            t = tl.reshape(
                tl.permute(tl.reshape(t, (X, B, D, D)), (0, 2, 3, 1)), (X * D, D * B)
            )
            total = tl.dot(t, lower1, acc=total)
            if Y2 > 0:
                total2 = tl.dot(t, lower2, acc=total2)
            if JOINT > 1:
                t = tl.dot(shared, other).to(tl.float16)
                t = tl.reshape(
                    tl.permute(tl.reshape(t, (X, B, D, D)), (0, 2, 3, 1)),
                    (X * D, D * B),
                )
                more = tl.dot(t, lower1, acc=more)
                if Y2 > 0:
                    more2 = tl.dot(t, lower2, acc=more2)
        target = out + x[:, None] * OX + c[:, None] * OP
        tl.store(target + y[None, :] * OY, total.to(tl.float16), mask=rows)
        if Y2 > 0:
            tl.store(target + y2[None, :] * OY, total2.to(tl.float16), mask=rows)
        if JOINT > 1:
            target = target + CHI * CHI * D
            tl.store(target + y[None, :] * OY, more.to(tl.float16), mask=rows)
            if Y2 > 0:
                tl.store(target + y2[None, :] * OY, more2.to(tl.float16), mask=rows)

    @triton.jit
    def _close_kernel(
        carry, m, site, behind, out,
        CHI: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, Y1: tl.constexpr, Y2: tl.constexpr,
        X: tl.constexpr, B: tl.constexpr,
    ):  # fmt: skip
        """kal, abu, ulrd, brs -> kds."""
        sample = tl.program_id(0)
        DD: tl.constexpr = D * D
        carry = carry + sample * CHI * CHI * D
        m = m + sample * CHI * CHI * D
        behind = behind + sample * CHI * CHI * D
        out = out + sample * CHI * CHI * D
        site = site + sample * DD * DD
        a = tl.arange(0, PAD)
        lk = tl.arange(0, D * X)
        l = lk // X
        k = tl.program_id(1) * X + lk % X
        bu = tl.arange(0, B * D)
        u = bu % D
        ul = tl.arange(0, DD)
        first = ul // D
        second = ul % D
        before = tl.load(
            carry + k[None, :] * CHI * D + a[:, None] * D + l[None, :],
            mask=(k[None, :] < CHI) & (a[:, None] < CHI), other=0.0,
        )  # fmt: skip
        # Rows (u, l), columns (r, d) of the site (u, l, r, d).
        middle = tl.load(site + ul[:, None] * DD + first[None, :] * D + second[None, :])
        s = tl.arange(0, Y1)
        total = tl.zeros((X * D, Y1), dtype=tl.float32)
        if Y2 > 0:
            s2 = Y1 + tl.arange(0, Y2)
            total2 = tl.zeros((X * D, Y2), dtype=tl.float32)
        for j in range(CHI // B):
            b = j * B + bu // D
            t = tl.dot(
                tl.load(m + a[None, :] * CHI * D + b[:, None] * D + u[:, None], mask=a[None, :] < CHI, other=0.0),
                before,
            ).to(tl.float16)  # fmt: skip
            t = tl.reshape(
                tl.permute(tl.reshape(t, (B, D, D, X)), (0, 3, 1, 2)), (B * X, DD)
            )
            t = tl.dot(t, middle).to(tl.float16)
            t = tl.reshape(
                tl.permute(tl.reshape(t, (B, X, D, D)), (1, 3, 0, 2)), (X * D, B * D)
            )
            after = behind + b[:, None] * D * CHI + u[:, None] * CHI
            total = tl.dot(t, tl.load(after + s[None, :]), acc=total)
            if Y2 > 0:
                total2 = tl.dot(t, tl.load(after + s2[None, :]), acc=total2)
        kd = tl.arange(0, X * D)
        k = tl.program_id(1) * X + kd // D
        target = out + k[:, None] * D * CHI + (kd % D)[:, None] * CHI
        tl.store(target + s[None, :], total.to(tl.float16), mask=k[:, None] < CHI)
        if Y2 > 0:
            tl.store(target + s2[None, :], total2.to(tl.float16), mask=k[:, None] < CHI)

    @triton.jit
    def _sketch_kernel(
        m, behind, site, vectors, out,
        CHI: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr,
        X: tl.constexpr, B: tl.constexpr, STATES: tl.constexpr, SITES: tl.constexpr, VECTORS: tl.constexpr, JOINT: tl.constexpr,
    ):  # fmt: skip
        """abu, brs, Pulrd, ds -> Pals, for ``JOINT`` states at once as in ``_move_kernel``."""
        sample = tl.program_id(0)
        state = tl.program_id(1) * JOINT
        DD: tl.constexpr = D * D
        m = m + sample * CHI * CHI * D
        behind = behind + sample * CHI * CHI * D
        vectors = vectors + sample % VECTORS * D * CHI
        site = site + (sample % SITES * STATES + state) * DD * DD
        out = out + (sample * STATES + state) * CHI * CHI * D
        b = tl.arange(0, PAD)
        au = tl.arange(0, X * D)
        a = tl.program_id(2) * X + au // D
        rs = tl.arange(0, D * B)
        ur = tl.arange(0, DD)
        first = ur // D
        second = ur % D
        upper = tl.load(
            m + a[:, None] * CHI * D + b[None, :] * D + (au % D)[:, None],
            mask=(a[:, None] < CHI) & (b[None, :] < CHI), other=0.0,
        )  # fmt: skip
        # Rows (u, r), columns (l, d) of the site (u, l, r, d).
        middle = tl.load(
            site + first[:, None] * D * DD + second[:, None] * D + first[None, :] * DD + second[None, :]
        )  # fmt: skip
        if JOINT > 1:
            other = tl.load(
                site + DD * DD + first[:, None] * D * DD + second[:, None] * D + first[None, :] * DD + second[None, :]
            )  # fmt: skip
        rows = tl.arange(0, X * B)
        bond = tl.program_id(2) * X + rows // B
        for j in range(CHI // B):
            s = j * B + rs % B
            t = tl.dot(
                upper,
                tl.load(behind + b[:, None] * D * CHI + (rs // B)[None, :] * CHI + s[None, :], mask=b[:, None] < CHI, other=0.0),
            ).to(tl.float16)  # fmt: skip
            t = tl.reshape(
                tl.permute(tl.reshape(t, (X, D, D, B)), (0, 3, 1, 2)), (X * B, DD)
            )
            shared = t
            s = j * B + rows % B
            weights = tl.load(vectors + second[None, :] * CHI + s[:, None])
            t = tl.dot(shared, middle) * weights
            t = tl.sum(tl.reshape(t, (X * B, D, D)), axis=2)
            left = tl.arange(0, D)
            tl.store(
                out + bond[:, None] * D * CHI + left[None, :] * CHI + s[:, None],
                t.to(tl.float16), mask=bond[:, None] < CHI,
            )  # fmt: skip
            if JOINT > 1:
                t = tl.dot(shared, other) * weights
                t = tl.sum(tl.reshape(t, (X * B, D, D)), axis=2)
                tl.store(
                    out + CHI * CHI * D + bond[:, None] * D * CHI + left[None, :] * CHI + s[:, None],
                    t.to(tl.float16), mask=bond[:, None] < CHI,
                )  # fmt: skip

    @triton.jit
    def _hole_kernel(
        left, top, right, bottom, out,
        CHI: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, X: tl.constexpr, B: tl.constexpr,
    ):  # fmt: skip
        """aib, acu, cpe, bed -> uipd."""
        sample = tl.program_id(0)
        DD: tl.constexpr = D * D
        offset = sample * CHI * CHI * D
        left = left + offset
        top = top + offset
        right = right + offset
        bottom = bottom + offset
        a = tl.arange(0, PAD)
        inside = a < CHI
        n = tl.arange(0, X * D)
        first = n // D
        second = n % D
        m = tl.arange(0, D * B)
        bond = m // B
        total = tl.zeros((DD, DD), dtype=tl.float32)
        for j in range(CHI // X):
            c = j * X + first
            # Rows (c, u) of the upper boundary and (c, p) of the right environment.
            upper = tl.load(
                top + a[None, :] * CHI * D + c[:, None] * D + second[:, None],
                mask=inside[None, :], other=0.0,
            )  # fmt: skip
            after = tl.load(
                right + c[:, None] * D * CHI + second[:, None] * CHI + a[None, :],
                mask=inside[None, :], other=0.0,
            )  # fmt: skip
            for k in range(CHI // B):
                b = k * B + m % B
                t = tl.dot(
                    upper,
                    tl.load(left + a[:, None] * D * CHI + bond[None, :] * CHI + b[None, :], mask=inside[:, None], other=0.0),
                ).to(tl.float16)  # fmt: skip
                t = tl.reshape(
                    tl.permute(tl.reshape(t, (X, D, D, B)), (1, 2, 0, 3)), (DD, X * B)
                )
                r = tl.dot(
                    after,
                    tl.load(bottom + b[None, :] * CHI * D + a[:, None] * D + bond[None, :], mask=inside[:, None], other=0.0),
                ).to(tl.float16)  # fmt: skip
                r = tl.reshape(
                    tl.permute(tl.reshape(r, (X, D, D, B)), (0, 3, 1, 2)), (X * B, DD)
                )
                total = tl.dot(t, r, acc=total)
        ui = tl.arange(0, DD)
        tl.store(out + sample * DD * DD + ui[:, None] * DD + ui[None, :], total)

    @triton.jit
    def _orthonormal_kernel(
        y_ptr, out,
        CHI: tl.constexpr, ROWS: tl.constexpr, PAD: tl.constexpr, R: tl.constexpr, PRECISION: tl.constexpr,
    ):  # fmt: skip
        """The three passes of ``einsum.orthonormal`` on (ROWS, CHI), with R rows at a time."""
        sample = tl.program_id(0)
        y_ptr = y_ptr + sample * ROWS * CHI
        out = out + sample * ROWS * CHI
        n = tl.arange(0, PAD)
        r = tl.arange(0, R)
        inside = n < CHI
        eye = (n[:, None] == n[None, :]).to(tl.float32)
        first = eye
        second = eye
        for turn in range(3):
            gram = tl.zeros((PAD, PAD), dtype=tl.float32)
            for k in range(ROWS // R):
                y = tl.load(
                    y_ptr + (k * R + r)[:, None] * CHI + n[None, :],
                    mask=inside[None, :],
                    other=0.0,
                ).to(tl.float32)
                if turn > 0:
                    y = tl.dot(y, first, input_precision=PRECISION)
                if turn > 1:
                    y = tl.dot(y, second, input_precision=PRECISION)
                gram += tl.dot(tl.trans(y), y, input_precision=PRECISION)
            trace = tl.sum(tl.sum(gram * eye, axis=1), axis=0)
            shift = tl.where(turn == 0, 100.0 * trace, 5.0 * CHI)
            gram += eye * (1.1920929e-07 * shift)
            # Columns beyond CHI are empty: put ones on the diagonal there.
            gram = tl.where((n[:, None] == n[None, :]) & (n[:, None] >= CHI), 1.0, gram)
            # Elimination of [gram | 1] gives the inverse of the Cholesky factor up to the scale of its rows.
            inverse = eye
            scale = tl.zeros((PAD,), dtype=tl.float32)
            for j in range(CHI):
                here = n[:, None] == j
                row = tl.sum(tl.where(here, gram, 0.0), axis=0)
                solved = tl.sum(tl.where(here, inverse, 0.0), axis=0)
                pivot = tl.sum(tl.where(n == j, row, 0.0), axis=0)
                factor = tl.where(n > j, row / pivot, 0.0)
                gram = gram - factor[:, None] * row[None, :]
                inverse = inverse - factor[:, None] * solved[None, :]
                scale = tl.where(n == j, tl.rsqrt(pivot), scale)
            step = tl.trans(inverse * scale[:, None])
            if turn == 0:
                first = step
            elif turn == 1:
                second = step
            else:
                for k in range(ROWS // R):
                    y = tl.load(
                        y_ptr + (k * R + r)[:, None] * CHI + n[None, :],
                        mask=inside[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    y = tl.dot(y, first, input_precision=PRECISION)
                    y = tl.dot(y, second, input_precision=PRECISION)
                    y = tl.dot(y, step, input_precision=PRECISION)
                    tl.store(
                        out + (k * R + r)[:, None] * CHI + n[None, :],
                        y.to(tl.float16),
                        mask=inside[None, :],
                    )


def _sizes(chi):
    """Constants that depend on the bond dimension: tiles without padding where that is possible."""
    power = 1 << (chi.bit_length() - 1)
    rest = chi - power
    # Triton multiplies matrices only if the inner dimension is at least 16.
    pad = max(16, power if rest == 0 else 2 * power)
    whole = rest & (rest - 1) == 0
    tile = 16 if chi % 16 == 0 else 8
    return dict(
        CHI=chi,
        PAD=pad,
        Y1=power if whole else pad,
        Y2=rest if whole else 0,
        X=tile,
        B=8,
    ), (2 if tile == 8 else 4)


def _call(kernel, arguments, shape, grid, warps, dtype=None, **constants):
    out = jax.ShapeDtypeStruct(shape, dtype or arguments[0].dtype)
    return triton_call(kernel, arguments, out, grid, warps, **constants)


def _batched(function, otherwise, periodic=()):
    """Let ``vmap`` call ``function`` once with a leading axis for all batch axes together.

    The arguments at the positions ``periodic`` are not copied along an axis that they lack. Their
    leading axis can be shorter than that of the others, and entry ``i % len(v)`` belongs to ``i``. All
    samples then read the same site tensors, from the cache of the GPU.

    At the edges of the lattice some bonds have dimension 1. The kernels have fixed sizes, and these
    contractions are small, so ``otherwise`` does them.
    """

    @jax.custom_batching.custom_vmap
    def flat(*arguments):
        return function(*arguments)

    @flat.def_vmap
    def merge(size, mapped, *arguments):
        first = arguments[0]
        inner = first.shape[1] if mapped[0] else len(first)

        def expand(k, v):
            if not mapped[k]:
                if k in periodic:
                    return v
                v = jnp.broadcast_to(v, (size, *v.shape))
            period = v.shape[1]
            if period != inner:
                shape = (size, inner // period, *v.shape[1:])
                v = jnp.broadcast_to(v[:, None], shape).reshape(
                    size, inner, *v.shape[2:]
                )
            return v.reshape(size * inner, *v.shape[2:])

        out = flat(*(expand(k, v) for k, v in enumerate(arguments)))
        return out.reshape(size, inner, *out.shape[1:]), True

    def call(*arguments):
        # The last three legs of the tensors contain every bond.
        if any(1 in v.shape[-3:] for v in arguments):
            return otherwise(*arguments)
        return flat(*(v[None] for v in arguments))[0]

    return call


def _strides(legs, order, sizes):
    """Stride of every leg in ``order`` for an array stored with the axes ``legs``."""
    stride, out = 1, {}
    for leg in reversed(legs):
        out[leg] = stride
        stride *= sizes[leg]
    return [out[leg] for leg in order]


def _joint(states):
    """States of a site per program: two, which share the first product, or one if their number is odd."""
    return 2 - states % 2


def _ladder(environment, top, site, bottom, out, otherwise):
    """A move for given storage orders. Legs: aib, axc, cipd, byd -> xpy."""

    def call(env, upper, sites, lower):
        n, chi, D, states = len(env), upper.shape[1], sites.shape[-1], sites.shape[1]
        sizes = dict.fromkeys("abxy", chi) | dict.fromkeys("cdip", D)
        names = ["EA", "EI", "EB", "TA", "TX", "TC", "SC", "SI", "SP", "SD"]
        names += ["BB", "BY", "BD", "OX", "OP", "OY"]
        strides = [
            stride
            for legs, order in (
                (environment, "aib"), (top, "axc"), (site, "cipd"), (bottom, "byd"), (out, "xpy")
            )
            for stride in _strides(legs, order, sizes)
        ]  # fmt: skip
        constants, warps = _sizes(chi)
        shape = (n, states, *(sizes[leg] for leg in out))
        joint = _joint(states)
        grid = (n, states // joint, -(-chi // constants["X"]))
        return _call(
            _move_kernel, (env, upper, sites, lower), shape, grid, warps,
            D=D, STATES=states, SITES=len(sites), JOINT=joint, **constants, **dict(zip(names, strides)),
        )  # fmt: skip

    return _batched(call, otherwise, periodic=(2,))


#: ``einsum.move_right`` and ``move_left`` with an axis for the states of the site: the site is
#: (P, D, D, D, D) and the result (P, chi, D, chi).
move_right = _ladder("aib", "axc", "cipd", "byd", "xpy", einsum.move_right)
move_left = _ladder("aib", "xac", "cpid", "ybd", "xpy", einsum.move_left)
#: ``kdq,kal,abu,ulrd->qbr`` as carry, m, site[None], Q.
_project = _ladder(
    "bai", "axc", "cipd", "bdy", "yxp",
    lambda carry, m, sites, Q: einsum.project(carry, m, sites[0], Q)[None],
)  # fmt: skip


def project(carry, m, site, Q):
    return _project(carry, m, site[None], Q)[0]


@partial(_batched, otherwise=einsum.close)
def close(carry, m, site, behind):
    """``kal,abu,ulrd,brs->kds``."""
    n, chi, D = len(carry), m.shape[1], site.shape[-1]
    constants, warps = _sizes(chi)
    grid = (n, -(-chi // constants["X"]))
    return _call(
        _close_kernel,
        (carry, m, site, behind),
        (n, chi, D, chi),
        grid,
        warps,
        D=D,
        **constants,
    )


@partial(_batched, otherwise=einsum.sketch, periodic=(2, 3))
def sketch(m, behind, sites, vectors):
    """``abu,brs,Pulrd,ds->Pals``."""
    n, chi, D, states = len(m), m.shape[1], sites.shape[-1], sites.shape[1]
    constants, warps = _sizes(chi)
    for name in ("Y1", "Y2"):
        del constants[name]
    if chi % 16 == 0:
        constants["B"] = 16
    joint = _joint(states)
    grid = (n, states // joint, -(-chi // constants["X"]))
    return _call(
        _sketch_kernel, (m, behind, sites, vectors), (n, states, chi, D, chi), grid, warps,
        D=D, STATES=states, SITES=len(sites), JOINT=joint, VECTORS=len(vectors), **constants,
    )  # fmt: skip


@partial(_batched, otherwise=partial(einsum.hole, None))
def _hole(left, top, right, bottom):
    """``aib,acu,cpe,bed->uipd`` in single precision."""
    n, chi, D = len(left), top.shape[1], top.shape[-1]
    constants, _ = _sizes(chi)
    return _call(
        _hole_kernel, (left, top, right, bottom), (n, D, D, D, D), (n,), 4,
        dtype=jnp.float32, CHI=chi, D=D, PAD=constants["PAD"], X=8, B=8,
    )  # fmt: skip


def hole(site, *environment):
    return _hole(*environment)


@partial(_batched, otherwise=einsum.orthonormal)
def orthonormal(Y):
    """``einsum.orthonormal`` for a tall matrix."""
    n, rows, chi = Y.shape
    precision = "tf32x3" if "NVIDIA" in jax.devices()[0].device_kind else "ieee"
    return _call(
        _orthonormal_kernel, (Y,), Y.shape, (n,), 1,
        CHI=chi, ROWS=rows, PAD=_sizes(chi)[0]["PAD"], R=64, PRECISION=precision,
    )  # fmt: skip
