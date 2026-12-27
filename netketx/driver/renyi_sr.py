"""NetKet SR with the real-spin metric of Lu, Giudice & Cirac, Appendix A."""

from math import inf

import jax
import jax.numpy as jnp
import netket as nk
from netket.optimizer.qgt.qgt_jacobian import QGTJacobian_DefaultConstructor


def positive_shift(shift: float) -> float:
    if not 0 < shift < inf:
        raise ValueError("SR needs a finite, strictly positive diagonal shift.")
    return shift


def _paired_qgt(state, **kwargs):
    """Use independent P × P chains, not the Q samples of the doubled state."""
    if state.raw:
        raise TypeError("Paired SR requires a log kernel, not raw amplitudes.")
    samples = state.diagonal.samples
    if samples.shape[0] % 2 or samples.shape[0] < 2:
        raise ValueError("Effective SR needs an even number of diagonal chains.")
    left, right = jnp.split(samples, 2, axis=0)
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


@jax.default_matmul_precision("highest")
def _solve(qgt, force, *, x0=None):
    """Use the smaller system. A general Rényi force need not lie in range(Xᵀ)."""
    x, shift = qgt.O, qgt.diag_shift
    solve = nk.optimizer.solver.cholesky
    if x.shape[1] <= x.shape[0]:
        update, _ = solve(qgt, force)
    else:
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


def renyi_sr(diag_shift: float = 0.05) -> nk.optimizer.SR:
    """Precondition the two-distribution gradient.

    ``SR.info`` holds ‖S update − g‖ as ``residual``, its ratio to ‖g‖ as
    ``relative_residual``, and ``solver_failed``. The ratio of a good update can be far
    above 1 if the derivatives of a pair of samples are very large.
    """
    return nk.optimizer.SR(
        qgt=_paired_qgt, solver=_solve, diag_shift=positive_shift(diag_shift)
    )
