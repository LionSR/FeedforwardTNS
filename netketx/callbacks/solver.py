"""Stop a run whose parameter update is invalid."""

import jax
import jax.numpy as jnp
from netket.callbacks import AbstractCallback


@jax.jit
def _all_finite(tree):
    return jnp.array([jnp.isfinite(x).all() for x in jax.tree.leaves(tree)]).all()


class StopOnFailedSolve(AbstractCallback):
    """Raise before a failed or non-finite update reaches the parameters.

    A solver reports a failure as ``solver_failed`` in its info. NetKet's own
    solvers do not set it; their updates, like those without a solver, only have to
    be finite. The check covers what the driver hands to its optimizer, not an
    overflow in the optimizer itself.

    ``netket.callbacks.InvalidLossStopping`` acts only after the parameters have
    changed, and a checkpointer then saves them.
    """

    def before_parameter_update(self, step, log_data, driver):
        # VMC_SR solves itself; other drivers leave it to their preconditioner.
        preconditioner = getattr(driver, "preconditioner", None)
        info = getattr(driver, "info", None) or getattr(preconditioner, "info", None)
        if isinstance(info, dict) and info.get("solver_failed", False):
            raise FloatingPointError(f"SR solve failed at step {step}: {info}")
        if not _all_finite(driver._dp):
            raise FloatingPointError(
                f"The update at step {step} is not finite; loss: {driver._loss_stats}"
            )
