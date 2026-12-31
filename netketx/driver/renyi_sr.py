"""NetKet SR with the real-spin metric of Lu, Giudice & Cirac, Appendix A."""

from functools import partial
from math import inf

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from netket.optimizer.qgt.qgt_jacobian import QGTJacobianDenseT

from ._contrasts import Contrasts


def positive_shift(shift: float) -> float:
    if not 0 < shift < inf:
        raise ValueError("SR needs a finite, strictly positive diagonal shift.")
    return shift


def _pairs_within(sectors):
    """Indices of ``len(sectors) // 2`` pairs of samples with equal ``sectors``.

    Every sample is in one pair at most. A sector with an odd number of samples leaves one out, and a few
    pairs are repeated instead, so that the shape does not change from step to step.
    """
    order = np.argsort(sectors, kind="stable")
    ordered = sectors[order]
    pairs = []
    start = 0
    while start + 1 < len(order):
        equal = ordered[start] == ordered[start + 1]
        if equal:
            pairs.append(order[start : start + 2])
        start += 2 if equal else 1
    if len(pairs) < 2:
        raise ValueError("A centered metric needs at least two pairs in equal sectors.")
    return np.resize(pairs, (len(sectors) // 2, 2)).T


def _paired_qgt(state, *, sector=None, diag_shift=0.0, diag_scale=None):
    """Use independent P × P chains, not the Q samples of the doubled state."""
    if state.raw:
        raise TypeError("Paired SR requires a log kernel, not raw amplitudes.")
    samples = state.diagonal.samples
    if samples.shape[0] % 2 or samples.shape[0] < 2:
        raise ValueError("Effective SR needs an even number of diagonal chains.")
    if sector is None:
        left, right = jnp.split(samples, 2, axis=0)
    else:
        # One sample per chain: later samples of a chain are not independent of the first.
        if samples.shape[1] != 1:
            raise ValueError("Pairs within a sector need one sample per chain.")
        left, right = _pairs_within(np.asarray(sector(samples[:, 0])))
        left, right = samples[left], samples[right]
    pairs = jnp.concatenate((left, right), axis=-1)
    if pairs.shape[0] * pairs.shape[1] < 2:
        raise ValueError("A centered metric needs at least two pairs.")
    if nk.jax.tree_leaf_iscomplex(state.parameters):
        raise ValueError("This metric is for real spin parameters only.")
    if diag_scale is not None:
        raise ValueError("This metric takes no diag_scale.")
    rows = nk.jax.jacobian(
        state.model.apply,
        state.parameters,
        pairs.reshape(-1, pairs.shape[-1]),
        state.model_state,
        mode="real",
        dense=True,
        center=False,
        chunk_size=state.chunk_size_grad or state.chunk_size,
    )
    # NetKet's class handles the parameter PyTree on both sides of the linear solve.
    return QGTJacobianDenseT(
        O=Contrasts(jnp.linalg.norm(rows, axis=1))(rows),
        scale=None,
        mode="real",
        _params_structure=jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), state.parameters
        ),
        diag_shift=diag_shift,
    )


@jax.default_matmul_precision("highest")
def _solve(qgt, force, *, x0=None):
    """Use the smaller system. A general Rényi force need not lie in range(Xᵀ)."""
    x, shift = qgt.O, qgt.diag_shift
    if x.shape[1] <= x.shape[0]:
        # The normal equations would square the largest row. A QR factorization that begins with it does not.
        rows = jnp.concatenate(
            (x[::-1], jnp.sqrt(shift) * jnp.eye(x.shape[1], dtype=x.dtype))
        )
        factor = jnp.linalg.qr(rows, mode="r")
        triangular = partial(jax.scipy.linalg.solve_triangular, factor)
        update = triangular(triangular(force, trans=1))
    else:
        kernel = (x @ x.T).at[jnp.diag_indices(x.shape[0])].add(shift)
        y, _ = nk.optimizer.solver.cholesky(kernel, x @ force)
        update = (force - x.T @ y) / shift

    # Check the reconstructed update, not just the dual solve. NetKet applies
    # the shifted metric via X and Xᵀ without forming a parameter matrix.
    error = qgt @ update - force
    residual = jnp.linalg.norm(error)
    norm = jnp.linalg.norm(force)
    # With a zero force the exact solution and its absolute residual are zero.
    relative = residual / jnp.where(norm == 0, 1, norm)
    # Failure to beat a zero update is a breakdown, not an accuracy tolerance. SR
    # minimizes u·Su/2 − u·f, which is 0 at u = 0, so an update that beats zero has
    # u·Su < 2 u·f. The residual ‖Su − f‖ cannot decide this: a single pair near a
    # zero of ρ(s,t) can make S so large that the rounding errors of a good update
    # alone leave a residual above ‖f‖. For the same reason u·Su leaves out what the
    # rounding of u contributes to each row.
    rounding = 8 * jnp.finfo(x.dtype).eps * jnp.linalg.norm(x, axis=1)
    along = jnp.abs(x @ update) - rounding * jnp.linalg.norm(update)
    size = jnp.sum(jnp.maximum(along, 0) ** 2) + shift * (update @ update)
    failed = ~((residual == 0) | (size < 2 * (update @ force)))
    return update, {
        "residual": residual,
        "relative_residual": relative,
        "solver_failed": failed,
    }


def renyi_sr(diag_shift: float = 0.05, sector=None) -> nk.optimizer.SR:
    """Precondition the two-distribution gradient.

    ``SR.info`` holds ‖S update − g‖ as ``residual``, its ratio to ‖g‖ as
    ``relative_residual``, and ``solver_failed``. The ratio of a good update can be far
    above 1 if the derivatives of a pair of samples are very large.

    ``sector`` is for a density matrix that conserves a quantity: a function of configurations
    (samples, sites) that returns this quantity, for example ``lambda s: s.sum(-1)`` for the
    magnetization. Between two sectors ``rho(s, s')`` vanishes and its logarithm has no derivative, so the
    metric then takes only pairs within one sector.
    """
    return nk.optimizer.SR(
        qgt=partial(_paired_qgt, sector=sector),
        solver=_solve,
        diag_shift=positive_shift(diag_shift),
    )
