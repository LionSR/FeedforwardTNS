"""Stop a run whose stochastic reconfiguration could not be solved."""

from netket.callbacks import AbstractCallback


class StopOnFailedSolve(AbstractCallback):
    """Raise before a failed update reaches the parameters.

    A solver reports a failure as ``solver_failed`` in its info. NetKet's own
    solvers do not set it, and a solve without this entry is not checked.
    """

    def before_parameter_update(self, step, log_data, driver):
        # VMC_SR solves itself; other drivers leave it to their preconditioner.
        preconditioner = getattr(driver, "preconditioner", None)
        info = getattr(driver, "info", None) or getattr(preconditioner, "info", None)
        if isinstance(info, dict) and info.get("solver_failed", False):
            raise FloatingPointError(f"SR solve failed at step {step}: {info}")
