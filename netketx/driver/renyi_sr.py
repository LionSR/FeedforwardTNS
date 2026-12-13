"""Effective SR of Lu, Giudice & Cirac, Appendix A, for real spin parameters."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import netket as nk


@jax.jit
def shifted_dual_solve(X, g, shift):
    """Apply (X.T X + shift I)^-1 to an arbitrary force via Woodbury."""
    gram = X @ X.T
    gram = gram + shift * jnp.eye(gram.shape[0], dtype=gram.dtype)
    y = jax.scipy.linalg.solve(gram, X @ g, assume_a="pos")
    return (g - X.T @ y) / shift


@dataclass(frozen=True)
class RenyiMinSR:
    """Sample-space solve of effective SR, not a pure-state local-energy update.

    Pair distinct diagonal chains for the P x P metric of Appendix A. This is
    separate from the Q and P averages used in the gradient. Assumes nonzero
    kernel on the sampled pairs and a real signed kernel with real parameters.
    Materializes the sample Jacobian; use moderate batch sizes.
    """

    diag_shift: float = 0.05

    def __post_init__(self):
        if self.diag_shift <= 0:
            raise ValueError("Effective dual SR needs a strictly positive shift.")

    def __call__(self, state, gradient, step=None):
        if any(jnp.iscomplexobj(x) for x in jax.tree.leaves(state.parameters)):
            raise ValueError("This adapter supports real Ising parameters only.")
        samples = state.diagonal.samples
        if samples.shape[0] % 2 or samples.shape[0] < 2:
            raise ValueError("Use an even number of independent diagonal chains.")
        left, right = jnp.split(samples, 2, axis=0)
        pairs = jnp.concatenate((left, right), axis=-1).reshape(
            -1, 2 * samples.shape[-1]
        )
        if pairs.shape[0] < 2:
            raise ValueError("Need at least two pairs for a centered metric.")
        O = nk.jax.jacobian(
            state.model.apply,
            state.parameters,
            pairs,
            state.model_state,
            mode="real",
            center=True,
            dense=True,
        )
        X = O / jnp.sqrt(pairs.shape[0])
        g, unravel = ravel_pytree(gradient)
        return unravel(shifted_dual_solve(X, g, self.diag_shift))
