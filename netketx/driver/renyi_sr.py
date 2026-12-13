"""NetKet SR with the real-spin metric of Lu, Giudice & Cirac, Appendix A."""

import jax.numpy as jnp
import netket as nk
from netket.optimizer.qgt.qgt_jacobian import QGTJacobian_DefaultConstructor


def _paired_qgt(state, **kwargs):
    """Use independent P × P chains, not the Q samples of the doubled state."""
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
        chunk_size=state.chunk_size_grad,
        **kwargs,
    )


def _solve(qgt, force, *, x0=None):
    """Use the smaller system. A general Rényi force need not lie in range(Xᵀ)."""
    x, shift = qgt.O, qgt.diag_shift
    solve = nk.optimizer.solver.cholesky_with_fallback
    if x.shape[1] <= x.shape[0]:
        return solve(qgt, force)
    kernel = x @ x.T + shift * jnp.eye(x.shape[0], dtype=x.dtype)
    y, info = solve(kernel, x @ force)
    return (force - x.T @ y) / shift, info


def renyi_sr(diag_shift: float = 0.05) -> nk.optimizer.SR:
    """Precondition the existing two-distribution gradient, not a local-energy force."""
    if diag_shift <= 0:
        raise ValueError("Effective SR needs a strictly positive diagonal shift.")
    return nk.optimizer.SR(qgt=_paired_qgt, solver=_solve, diag_shift=diag_shift)
