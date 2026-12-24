"""Fused GPU kernels for one layer in a stack of three, see ``layers_einsum`` for the storage.

Every kernel is a ladder of three or four products for one tile of its result, as in ``triton``. Tiles have
power-of-two sizes, so the tables pad the bonds with zeros to 4. The inputs are in single precision
and the products in half precision. That is enough at low entropy only, see ``purification``. TF32 is no
better: the hardware cuts its inputs without rounding, so one kernel loses 0.2 %, always in the same
direction, and the stack 8 %. In full single precision the kernels are as slow as ``einsum``.
"""

import jax
import jax.numpy as jnp

from netketx._triton import triton_call

try:
    import jax_triton
    import triton
    import triton.language as tl
except ImportError:
    jax_triton = None


def available(chi, D, dtype, legs):
    # The tables pad the physical legs to powers of two. Wider ones exceed the shared memory of an A100.
    legs = 1 << (legs - 1).bit_length()
    return (
        jax_triton is not None
        and jax.default_backend() == "gpu"
        and dtype == jnp.float32
        and D in (3, 4)
        and 16 <= chi <= 128
        and chi % 8 == 0
        and chi * legs <= 256
    )


def table_size(D):
    """Size of the bonds in a table."""
    return 4


if jax_triton is not None:

    @triton.jit
    def _sketch_kernel(
        m, right, table, index, vectors, factors, out,
        CHI: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, X: tl.constexpr, B: tl.constexpr,
        U: tl.constexpr, V: tl.constexpr, O1: tl.constexpr, O2: tl.constexpr, OA: tl.constexpr,
    ):  # fmt: skip
        """apb, stbrvk, plurvd, dk -> stl a uk. O1, O2, OA are the strides of s1, s2 and l in the result."""
        n = tl.program_id(0)
        bonds = tl.program_id(2)
        LU: tl.constexpr = 4 * U
        RV: tl.constexpr = 4 * V
        m = m + n * CHI * CHI * D
        right = right + (n * D * D + bonds) * CHI * D * V * CHI
        table = table + tl.load(index + n) * 16 * LU * RV
        out = out + n * D * D * D * U * CHI * CHI + bonds // D * O1 + bonds % D * O2
        factor = tl.load(factors + n)
        b = tl.arange(0, PAD)
        ap = tl.arange(0, X * 4)
        a = tl.program_id(1) * X + ap // 4
        p = ap % 4
        upper = tl.load(
            m + (a[:, None] * D + p[:, None]) * CHI + b[None, :],
            mask=(a[:, None] < CHI) & (p[:, None] < D) & (b[None, :] < CHI), other=0.0,
        ).to(tl.float16)  # fmt: skip
        # Rows (p, r, v), columns (l, u, d) of the table (p, l, u, r, v, d).
        prv = tl.arange(0, 4 * RV)
        lud = tl.arange(0, LU * 4)
        middle = tl.load(
            table + ((prv // RV)[:, None] * LU + (lud // 4)[None, :]) * RV * 4
            + (prv % RV)[:, None] * 4 + (lud % 4)[None, :]
        ).to(tl.float16)  # fmt: skip
        rvk = tl.arange(0, RV * B)
        r = rvk // B // V
        v = rvk // B % V
        d = lud % 4
        ak = tl.arange(0, X * B)
        a = tl.program_id(1) * X + ak // B
        lu = tl.arange(0, LU)
        l = lu // U
        u = lu % U
        for j in range(CHI // B):
            k = j * B + rvk % B
            t = tl.load(
                right + ((b[:, None] * D + r[None, :]) * V + v[None, :]) * CHI + k[None, :],
                mask=(b[:, None] < CHI) & (r[None, :] < D), other=0.0,
            )  # fmt: skip
            t = tl.dot(upper, (t * factor).to(tl.float16)).to(tl.float16)
            t = tl.reshape(
                tl.permute(tl.reshape(t, (X, 4, RV, B)), (0, 3, 1, 2)), (X * B, 4 * RV)
            )
            k = j * B + ak % B
            weights = tl.load(
                vectors + d[None, :] * CHI + k[:, None], mask=d[None, :] < D, other=0.0
            )
            t = tl.dot(t, middle).to(tl.float32) * weights
            t = tl.sum(tl.reshape(t, (X * B, LU, 4)), axis=2)
            target = out + a[:, None] * D * U * CHI + k[:, None]
            tl.store(
                target + l[None, :] * OA + u[None, :] * CHI, t,
                mask=(a[:, None] < CHI) & (l[None, :] < D),
            )  # fmt: skip

    @triton.jit
    def _project_kernel(
        Q, left, table, index, m, factors, out,
        CHI: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, X: tl.constexpr, B: tl.constexpr,
        U: tl.constexpr, V: tl.constexpr, O1: tl.constexpr, O2: tl.constexpr, OA: tl.constexpr,
    ):  # fmt: skip
        """qdk, stqlua, plurvd, apb -> str k vb. O1, O2, OA are the strides of s1, s2 and r in the result."""
        n = tl.program_id(0)
        bonds = tl.program_id(2)
        LU: tl.constexpr = 4 * U
        RV: tl.constexpr = 4 * V
        Q = Q + n * CHI * CHI * D
        m = m + n * CHI * CHI * D
        left = left + (n * D * D + bonds) * CHI * D * U * CHI
        table = table + tl.load(index + n) * 16 * LU * RV
        out = out + n * D * D * D * V * CHI * CHI + bonds // D * O1 + bonds % D * O2
        factor = tl.load(factors + n)
        q = tl.arange(0, PAD)
        kd = tl.arange(0, X * 4)
        k = tl.program_id(1) * X + kd // 4
        d = kd % 4
        upper = tl.load(
            Q + (q[None, :] * D + d[:, None]) * CHI + k[:, None],
            mask=(q[None, :] < CHI) & (d[:, None] < D) & (k[:, None] < CHI), other=0.0,
        ).to(tl.float16)  # fmt: skip
        # Rows (d, l, u), columns (p, r, v) of the table (p, l, u, r, v, d).
        dlu = tl.arange(0, 4 * LU)
        prv = tl.arange(0, 4 * RV)
        middle = tl.load(
            table + ((prv // RV)[None, :] * LU + (dlu % LU)[:, None]) * RV * 4
            + (prv % RV)[None, :] * 4 + (dlu // LU)[:, None]
        ).to(tl.float16)  # fmt: skip
        lua = tl.arange(0, LU * B)
        l = lua // B // U
        u = lua // B % U
        ap = tl.arange(0, B * 4)
        p = ap % 4
        total = tl.zeros((X * RV, PAD), dtype=tl.float32)
        for j in range(CHI // B):
            a = j * B + lua % B
            t = tl.load(
                left + ((q[:, None] * D + l[None, :]) * U + u[None, :]) * CHI + a[None, :],
                mask=(q[:, None] < CHI) & (l[None, :] < D), other=0.0,
            )  # fmt: skip
            t = tl.dot(upper, (t * factor).to(tl.float16)).to(tl.float16)
            t = tl.reshape(
                tl.permute(tl.reshape(t, (X, 4, LU, B)), (0, 3, 1, 2)), (X * B, 4 * LU)
            )
            t = tl.dot(t, middle).to(tl.float16)
            t = tl.reshape(
                tl.permute(tl.reshape(t, (X, B, 4, RV)), (0, 3, 1, 2)), (X * RV, B * 4)
            )
            a = j * B + ap // 4
            lower = tl.load(
                m + (a[:, None] * D + p[:, None]) * CHI + q[None, :],
                mask=(p[:, None] < D) & (q[None, :] < CHI), other=0.0,
            )  # fmt: skip
            total = tl.dot(t, lower.to(tl.float16), acc=total)
        krv = tl.arange(0, X * RV)
        k = tl.program_id(1) * X + krv // RV
        r = krv % RV // V
        target = (
            out + k[:, None] * D * V * CHI + r[:, None] * OA + (krv % V)[:, None] * CHI
        )
        tl.store(
            target + q[None, :], total,
            mask=(k[:, None] < CHI) & (r[:, None] < D) & (q[None, :] < CHI),
        )  # fmt: skip

    @triton.jit
    def _close_kernel(
        left, m, table, index, right, left_factors, right_factors, out,
        CHI: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr, X: tl.constexpr, B: tl.constexpr,
        U: tl.constexpr, V: tl.constexpr,
    ):  # fmt: skip
        """stqlua, apb, plurvd, stbrvk -> qdk."""
        n = tl.program_id(0)
        LU: tl.constexpr = 4 * U
        RV: tl.constexpr = 4 * V
        left = left + n * D * D * CHI * D * U * CHI
        right = right + n * D * D * CHI * D * V * CHI
        m = m + n * CHI * CHI * D
        table = table + tl.load(index + n) * 16 * LU * RV
        out = out + n * CHI * CHI * D
        left_factor = tl.load(left_factors + n)
        right_factor = tl.load(right_factors + n)
        a = tl.arange(0, PAD)
        qlu = tl.arange(0, X * LU)
        q = tl.program_id(1) * X + qlu // LU
        l = qlu % LU // U
        u = qlu % U
        # Rows (p, l, u), columns (r, v, d) of the table.
        plu = tl.arange(0, 4 * LU)
        rvd = tl.arange(0, RV * 4)
        middle = tl.load(table + plu[:, None] * RV * 4 + rvd[None, :]).to(tl.float16)
        bp = tl.arange(0, B * 4)
        p = bp % 4
        brv = tl.arange(0, B * RV)
        r = brv % RV // V
        v = brv % V
        total = tl.zeros((X * 4, PAD), dtype=tl.float32)
        for bonds in range(D * D):
            before = tl.load(
                left + bonds * CHI * D * U * CHI + ((q[:, None] * D + l[:, None]) * U + u[:, None]) * CHI + a[None, :],
                mask=(q[:, None] < CHI) & (l[:, None] < D) & (a[None, :] < CHI), other=0.0,
            )  # fmt: skip
            before = (before * left_factor).to(tl.float16)
            for j in range(CHI // B):
                b = j * B + bp // 4
                upper = tl.load(
                    m + (a[:, None] * D + p[None, :]) * CHI + b[None, :],
                    mask=(a[:, None] < CHI) & (p[None, :] < D), other=0.0,
                )  # fmt: skip
                t = tl.dot(before, upper.to(tl.float16)).to(tl.float16)
                t = tl.reshape(
                    tl.permute(tl.reshape(t, (X, LU, B, 4)), (0, 2, 3, 1)),
                    (X * B, 4 * LU),
                )
                t = tl.dot(t, middle).to(tl.float16)
                t = tl.reshape(
                    tl.permute(tl.reshape(t, (X, B, RV, 4)), (0, 3, 1, 2)),
                    (X * 4, B * RV),
                )
                b = j * B + brv // RV
                after = tl.load(
                    right + bonds * CHI * D * V * CHI + ((b[:, None] * D + r[:, None]) * V + v[:, None]) * CHI + a[None, :],
                    mask=(r[:, None] < D) & (a[None, :] < CHI), other=0.0,
                )  # fmt: skip
                total = tl.dot(t, (after * right_factor).to(tl.float16), acc=total)
        qd = tl.arange(0, X * 4)
        q = tl.program_id(1) * X + qd // 4
        d = qd % 4
        tl.store(
            out + (q[:, None] * D + d[:, None]) * CHI + a[None, :], total,
            mask=(q[:, None] < CHI) & (d[:, None] < D) & (a[None, :] < CHI),
        )  # fmt: skip


def _tiles(chi, U, V, large, small):
    """The fastest tiles (rows, bond) on an A100, or smaller ones that fit the shared memory of a program.

    The largest matrices of a program have the boundary bond times a physical leg as one side.
    """
    return dict(zip("XB", large if chi * max(U, V) <= 128 else small))


def _call(kernel, arguments, shape, warps, columns=(), **constants):
    """Run ``kernel`` on ``X`` rows a program; ``columns`` is the rest of the grid."""
    n, chi = shape[0], constants["CHI"]
    out = jax.ShapeDtypeStruct(shape, jnp.float32)
    pad = 1 << (chi - 1).bit_length()
    grid = (n, -(-chi // constants["X"]), *columns)
    return triton_call(kernel, arguments, out, grid, warps, PAD=pad, **constants)


def _strides(order, active, D, size, chi):
    """Strides of s1, s2 and the active bond in a result with its bonds in ``order``."""
    inner = size * chi
    places = dict(zip(order, (D * chi * D * inner, chi * D * inner, inner)))
    return dict(O1=places["s1"], O2=places["s2"], OA=places[active])


def sketch(m, right, table, index, vectors, factors, order):
    n, D, _, chi, _, V, _ = right.shape
    U = table.shape[3]
    return _call(
        _sketch_kernel, (m, right, table, index, vectors, factors), (n, D, D, chi, D, U, chi),
        4, (D * D,), CHI=chi, D=D, U=U, V=V, **_strides(order, "l", D, U, chi),
        **_tiles(chi, U, V, (32, 16 if chi % 16 == 0 else 8), (16, 8)),
    )  # fmt: skip


def project(Q, left, table, index, m, factors, order):
    n, D, _, chi, _, U, _ = left.shape
    V = table.shape[5]
    return _call(
        _project_kernel, (Q, left, table, index, m, factors), (n, D, D, chi, D, V, chi),
        2, (D * D,), CHI=chi, D=D, U=U, V=V, **_strides(order, "r", D, V, chi),
        **_tiles(chi, U, V, (16, 8), (8, 8)),
    )  # fmt: skip


def close(left, m, table, index, right, left_factors, right_factors):
    n, D, _, chi, _, U, _ = left.shape
    V = right.shape[-2]
    return _call(
        _close_kernel, (left, m, table, index, right, left_factors, right_factors), (n, chi, D, chi),
        4, CHI=chi, D=D, U=U, V=V, **_tiles(chi, U, V, (32, 8), (8, 8)),
    )  # fmt: skip
