"""NetKet SR with the real-spin metric of Lu, Giudice & Cirac, Appendix A."""

from functools import partial
from math import inf

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from netket.optimizer.qgt.qgt_jacobian import QGTJacobian_DefaultConstructor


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


def _paired_qgt(state, *, sector=None, **kwargs):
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
    # NetKet's extension constructor centers and rescales the Jacobian and
    # handles the parameter PyTree on both sides of the linear solve.
    return QGTJacobian_DefaultConstructor(
        state.model.apply,
        state.parameters,
        state.model_state,
        pairs,
        dense=True,
        mode="real",
        chunk_size=state.chunk_size_grad or state.chunk_size,
        **kwargs,
    )


def _contrasts(x):
    """Rows ``h`` with ``h.T @ h == x.T @ x`` for centered rows ``x``, small ones first.

    One pair with a tiny ``rho(s, s')`` can have a derivative of 1e8. Centering puts a part of it into
    every row, and in the products of the rows the shift is then lost to rounding. The differences of a
    Helmert matrix remove the common part, so only the last row keeps the large derivative.
    """
    x = x[jnp.argsort(jnp.sum(x**2, axis=1))]
    k = jnp.arange(1, len(x), dtype=x.dtype)[:, None]
    return (jnp.cumsum(x, axis=0)[:-1] - k * x[1:]) / jnp.sqrt(k * (k + 1))


@jax.default_matmul_precision("highest")
def _solve(qgt, force, *, x0=None):
    """Use the smaller system. A general Rényi force need not lie in range(Xᵀ)."""
    x, shift = qgt.O, qgt.diag_shift
    solve = nk.optimizer.solver.cholesky
    if x.shape[1] <= x.shape[0]:
        update, _ = solve(qgt, force)
    else:
        x = _contrasts(x)
        kernel = (x @ x.T).at[jnp.diag_indices(x.shape[0])].add(shift)
        y, _ = solve(kernel, x @ force)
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
    # u·(Su − f) < u·f. The residual ‖Su − f‖ cannot decide this: a single pair near
    # a zero of ρ(s,t) can make S so large that the rounding errors of a good update
    # alone leave a residual above ‖f‖.
    failed = ~((residual == 0) | (update @ error < update @ force))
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
