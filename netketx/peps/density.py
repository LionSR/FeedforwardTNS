r"""Boundary environments of an open PEPDO without its double-layer tensors.

A density matrix element joins the row layer ``A[s]`` and the column layer ``conj(A[t])`` through the
Kraus leg of every site. A double-layer tensor has ``D**8`` entries, and a boundary absorbs it with
``D**12`` operations at ``chi = D**2``. Here a boundary passes through one layer after the other, which
takes ``D**10`` operations and keeps ``chi**2 D**2`` entries per site.

Up to ``D = FUSED`` the double layer is the better choice all the same: its tensors are small, and the two
steps of the layers read and write more memory than its larger product. The density matrix is then a PEPS
of bond dimension ``D**2``, and ``boundary`` does the rest.

A layer tensor has legs (up, left, right, down, Kraus); a boundary tensor has legs (left, right, and
towards the bulk the row and the column layer). See ``boundary`` for the truncation and the derivative.
"""

from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp

from . import kernels
from .boundary import (
    both_ways,
    complex_log,
    log_amplitude,
    normalize,
    reflect,
)
from .kernels.einsum import contract, orthonormal
from .network import Ket

#: Largest bond dimension at which the two layers are joined. On an A100 with chi = 2 D**2, joined layers
#: sample 2.5 times faster at D = 2 and 1.5 times at D = 3; the derivatives take equal time at D = 4.
FUSED = 3

#: Singular values of a sketch below this fraction of its norm are damped in the derivative of the basis.
CUT = 1e-3


def fuse(rows, cols):
    """The double-layer tensor (..., D**2, D**2, D**2, D**2) of two layers (..., D, D, D, D, K)."""
    out = contract("...ulrdk,...vpqek->...uvlprqde", rows, cols)
    return out.reshape(*out.shape[:-8], *(rows.shape[-2] ** 2,) * 4)


@jax.custom_jvp
def _basis(Y):
    """``orthonormal`` with a derivative for a sketch of nearly lower rank.

    With ``Y = Q R`` the space of the basis changes by ``(1 - Q Q^+) dY R^-1``. A rotation within the
    basis cancels in the network, so it is left out. The small singular values of ``R`` are damped below
    ``CUT``: their inverse amplifies rounding errors, and in single precision the derivative of one local
    energy in about ten thousand was wrong by its own size.

    The derivative solves small systems in double precision. Without ``jax_enable_x64`` they stay in single
    precision, and the outliers of the derivative are larger.
    """
    return orthonormal(Y)


@_basis.defjvp
def _basis_jvp(primals, tangents):
    (Y,), (dY,) = primals, tangents
    Q = _basis(Y)
    R = (Q.conj().T @ Y).astype(jnp.promote_types(Y.dtype, jnp.float64))
    gram = R @ R.conj().T
    damping = CUT**2 * jnp.trace(gram).real
    gram = gram + damping * jnp.eye(len(gram), dtype=gram.dtype)
    factor = jnp.linalg.cholesky(gram), True
    # The second term removes most of the error of the damping at the larger singular values.
    first = jax.scipy.linalg.cho_solve(factor, R)
    inverse = first + damping * jax.scipy.linalg.cho_solve(factor, first)
    return Q, (dY - Q @ (Q.conj().T @ dY)) @ inverse.conj().T.astype(Y.dtype)


def _mirror(boundary):
    return boundary[::-1].swapaxes(1, 2)


def _trivial_boundary(layer, chi):
    L, D = layer.shape[0], layer.shape[-2]
    return jnp.zeros_like(layer, shape=(L, chi, chi, D, D)).at[:, 0, 0, 0, 0].set(1)


def _absorb_row(boundary, rows, cols, chi):
    """``boundary.absorb_row`` for a row of two layers, each (L, D, D, D, D, K)."""
    L, D = rows.shape[0], rows.shape[-2]
    real = jnp.finfo(rows.dtype).dtype
    v, w = jax.random.normal(jax.random.key(0), (2, L, D, chi), real)
    # The random vectors are products over the layers, so each layer takes its own factor.
    row_sketch = contract("xulrdk,xds->xulrks", rows, v)
    col_sketch = contract("xulrdk,xds->xulrks", cols, w)

    def sketch(behind, site):
        m, A, B = site
        out = contract("abuv,brqs->auvrqs", m, behind)
        out = contract("auvrqs,ulrks->avqlks", out, A)
        out = contract("avqlks,vpqks->alps", out, B)
        return normalize(out)[0], behind

    end = jnp.zeros_like(rows, shape=(chi, D, D, chi)).at[0, 0, 0].set(1)
    _, behind = jax.lax.scan(
        sketch, end, (boundary, row_sketch, col_sketch), reverse=True
    )
    return _project_row(boundary, rows, cols, behind)


def _project_row(boundary, rows, cols, behind):
    """``boundary.project_row`` for two layers; ``behind`` is (L, chi, D, D, new chi)."""
    old, D, _, chi = behind.shape[1:]

    def project(carry, site):
        m, A, B, behind = site
        block = contract("calp,abuv->clpbuv", carry, m)
        block = contract("clpbuv,ulrdk->cpbvrdk", block, A)
        block, lognorm = normalize(contract("cpbvrdk,vpqek->cdebrq", block, B))
        sample = contract("cdebrq,brqs->cdes", block, behind)
        Q = _basis(sample.reshape(chi * D * D, chi)).reshape(chi, D, D, chi)
        return contract("cdej,cdebrq->jbrq", Q.conj(), block), (Q, lognorm)

    start = jnp.zeros_like(rows, shape=(chi, old, D, D)).at[0, 0, 0, 0].set(1)
    rest, (Q, lognorms) = jax.lax.scan(project, start, (boundary, rows, cols, behind))
    last = (
        jnp.zeros_like(Q[-1])
        .at[..., 0]
        .set(contract("...k,k->...", Q[-1], rest[:, 0, 0, 0]))
    )
    return jnp.moveaxis(Q.at[-1].set(last), -1, 2), jnp.sum(lognorms)


def _enter(left, top, A):
    """A row environment (top bond, row bond, column bond, bottom bond) after the top and one layer."""
    out = contract("alpc,abuv->lpcbuv", left, top)
    return contract("lpcbuv,ulrdk->pcbvrdk", out, A)


def _close_row(top, rows, cols, bottom):
    """Value and logarithm of the norm of one row, and the environments before every column."""
    chi, D = top.shape[-3], top.shape[-1]
    closed = jnp.zeros_like(top, shape=(chi, D, D, chi)).at[0, 0, 0, 0].set(1)

    def step(left, column):
        t, A, B, b = column
        out = contract("pcbvrdk,vpqek->cbrqde", _enter(left, t, A), B)
        new, lognorm = normalize(contract("cbrqde,cfde->brqf", out, b))
        return new, (left, lognorm)

    last, (lefts, lognorms) = jax.lax.scan(step, closed, (top, rows, cols, bottom))
    return last[0, 0, 0, 0], jnp.sum(lognorms), lefts


def _row_derivatives(top, rows, cols, bottom):
    """``_close_row`` and the logarithmic derivatives with respect to both layers."""
    value, lognorm, lefts = _close_row(top, rows, cols, bottom)
    closed = jnp.zeros_like(lefts[0]).at[0, 0, 0, 0].set(1)

    def step(right, column):
        t, A, B, b, left = column
        behind = contract("brqf,cfde->brqcde", right, b)
        # The layer that is differentiated is left out, so no D**8 tensor appears.
        without = contract("alpc,abuv->lpcbuv", left, t)
        out = contract("lpcbuv,vpqek->lcbuqek", without, B)
        row_hole = contract("lcbuqek,brqcde->ulrdk", out, behind)
        out = contract("lpcbuv,ulrdk->pcbvrdk", without, A)
        col_hole = contract("pcbvrdk,brqcde->vpqek", out, behind)
        out = contract("brqcde,vpqek->brcdvpk", behind, B)
        out = contract("brcdvpk,ulrdk->bcvpul", out, A)
        new = contract("bcvpul,abuv->alpc", out, t)
        holes = tuple(
            hole / jnp.sum(hole * layer)
            for hole, layer in ((row_hole, A), (col_hole, B))
        )
        return normalize(new)[0], holes

    _, holes = jax.lax.scan(
        step, closed, (top, rows, cols, bottom, lefts), reverse=True
    )
    return value, lognorm, holes


def _absorb_pair(boundaries, rows, cols, chi):
    return jax.vmap(_absorb_row, (0, 0, 0, None))(boundaries, rows, cols, chi)


def all_boundaries(rows, cols, chi, wrap=lambda step: step):
    """The boundaries above every row and those below it, and the logarithms of the norms of every step.

    ``wrap`` transforms the step of the scan, for example ``jax.checkpoint``.
    """

    def absorb(boundaries, new):
        after, lognorm = _absorb_pair(boundaries, *new, chi)
        return after, (boundaries, lognorm)

    start = jnp.stack([_trivial_boundary(rows, chi)] * 2)
    layers = both_ways(rows, 1)[:-1], both_ways(cols, 1)[:-1]
    last, (before, lognorms) = jax.lax.scan(wrap(absorb), start, layers)
    boundaries = jnp.concatenate([before, last[None]])
    return boundaries[:, 0], boundaries[::-1, 1], lognorms


def log_density(rows, cols, chi):
    r"""Complex :math:`\ln\rho(s, t)` of two layers (L, L, D, D, D, D, K).

    ``cols`` is already conjugated. The derivative is that of ``boundary.log_amplitude``.
    """
    if rows.shape[-2] <= FUSED:
        sites = fuse(rows, cols)
        kernel = kernels.choose("auto", chi, sites.shape[-1], sites.dtype)
        return log_amplitude(sites, chi, kernel)
    return _log_density(rows, cols, chi)


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _log_density(rows, cols, chi):
    """``log_density`` with separate layers."""
    L = rows.shape[0]
    middle = L // 2
    above = L - 1 - middle
    start = jnp.stack([_trivial_boundary(rows, chi)] * 2)
    (top, bottom), lognorms = jax.lax.scan(
        lambda pair, new: _absorb_pair(pair, *new, chi),
        start,
        (both_ways(rows, 1)[:above], both_ways(cols, 1)[:above]),
    )
    for k in range(above, middle):
        top, lognorm = _absorb_row(top, rows[k], cols[k], chi)
        lognorms = jnp.append(lognorms, lognorm)
    value, lognorm, _ = _close_row(top, rows[middle], cols[middle], bottom)
    return complex_log(value, lognorm + jnp.sum(lognorms))


@_log_density.defjvp
def _log_density_jvp(chi, primals, tangents):
    rows, cols = primals
    top, bottom, lognorms = all_boundaries(rows, cols, chi)
    logs = jnp.concatenate([jnp.zeros_like(lognorms[:1]), jnp.cumsum(lognorms, axis=0)])
    value, lognorm, holes = jax.lax.map(
        lambda row: _row_derivatives(*row),
        (top, rows, cols, bottom),
    )
    middle = rows.shape[0] // 2
    total = lognorm[middle] + logs[middle, 0] + logs[::-1][middle, 1]
    out = complex_log(value[middle], total)
    change = sum(jnp.sum(h * d) for h, d in zip(holes, tangents))
    return out, change.astype(out.dtype)


def density_network(tensors, chi):
    """The network that a sweep over a PEPDO needs, for tensors (L, L, d, D, D, D, D, K).

    State ``s * d + t`` of a site has row state ``s`` and column state ``t``.
    """
    if tensors.shape[-2] > FUSED:
        return Density(tensors, chi)
    table = fuse(tensors[:, :, :, None], tensors[:, :, None].conj())
    return Ket.build(table.reshape(*table.shape[:2], -1, *table.shape[4:]), chi)


@partial(jax.tree_util.register_dataclass, data_fields=["tensors"], meta_fields=["chi"])
@dataclass(frozen=True)
class Density:
    """``network.Ket`` for a density matrix with separate layers, see ``density_network``.

    Args:
        tensors: (L, L, d, D, D, D, D, K).
        chi: bond dimension of the boundary.
    """

    tensors: jax.Array
    chi: int

    def _layers(self, y, x, state):
        s, t = jnp.divmod(state, self.tensors.shape[2])
        return self.tensors[y, x, s], self.tensors[y, x, t].conj()

    def truncated(self, chi):
        return replace(self, chi=chi)

    def reflected(self):
        return replace(self, tensors=reflect(self.tensors))

    def boundary(self):
        return _trivial_boundary(self.tensors, self.chi)

    def absorb(self, boundary, y, states, from_below=False):
        boundary = self.boundary() if boundary is None else boundary
        layers = self._layers(y, jnp.arange(len(states)), states)
        if from_below:
            layers = [layer.swapaxes(-5, -2) for layer in layers]
        return _absorb_row(boundary, *layers, self.chi)[0]

    def absorb_above(self, boundary, y, states, lefts):
        boundary = self.boundary() if boundary is None else boundary
        layers = self._layers(y, jnp.arange(len(states)), states)
        layers = [layer[::-1].swapaxes(-4, -3) for layer in layers]
        new, lognorm = _project_row(_mirror(boundary), *layers, jnp.stack(lefts[::-1]))
        return _mirror(new), lognorm

    def closed(self):
        D = self.tensors.shape[-2]
        shape = (self.chi, D, D, self.chi)
        return jnp.zeros_like(self.tensors, shape=shape).at[0, 0, 0, 0].set(1)

    def move_right(self, left, top, y, x, states, bottom):
        def include(state):
            A, B = self._layers(y, x, state)
            out = contract("pcbvrdk,vpqek->cbrqde", _enter(left, top, A), B)
            return contract("cbrqde,cfde->brqf", out, bottom)

        return jax.vmap(include)(states)

    def move_left(self, right, top, y, x, state, bottom):
        A, B = self._layers(y, x, state)
        out = contract("brqf,cfde->brqcde", right, bottom)
        out = contract("brqcde,vpqek->brcdvpk", out, B)
        out = contract("brcdvpk,ulrdk->bcvpul", out, A)
        return contract("bcvpul,abuv->alpc", out, top)
