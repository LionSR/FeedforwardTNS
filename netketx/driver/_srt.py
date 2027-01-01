"""What the drivers with a factorized Jacobian share."""

from typing import Any

import jax
import jax.numpy as jnp
from netket._src.driver.vmc_sr import _MCMC_DIAGNOSTICS_MAX_LAG
from netket.driver import VMC_SR
from netket.stats import online_statistics
from netket.utils import struct

from netketx.operator import NetworkOperator


def energies_and_jacobian(state, operator, dtype, sample):
    """Local estimators and the Jacobian on the samples of ``state``.

    The energies share the contractions of the derivatives if ``operator`` is a
    ``NetworkOperator`` with the precision ``dtype``.

    Args:
        sample: a function of the samples and the terms, or None, that returns the local estimators
            or None, and the Jacobian.

    Returns:
        The flattened samples, the local estimators and the Jacobian.
    """
    samples = state.samples.reshape(-1, state.hilbert.size)
    shared = (
        isinstance(operator, NetworkOperator) and operator.contraction_dtype == dtype
    )
    terms = operator.terms(state.model) if shared else None
    local_energies, jacobian = sample(samples, terms)
    if shared:
        local_energies = local_energies.reshape(state.samples.shape[:-1])
    else:
        local_energies = state.local_estimators(operator)
        local_energies = getattr(local_energies, "data", local_energies)
    return samples, local_energies, jacobian


class SampledSR(VMC_SR):
    """``netket.driver.VMC_SR`` for a Jacobian that a subclass keeps in a compressed form.

    A subclass defines ``compute_loss_and_update``. The system is always solved in the space of samples.
    """

    _jacobian_dtype: Any = struct.field(pytree_node=False, serialize=False)

    def __init__(self, *args, jacobian_dtype=None, **kwargs):
        if kwargs.get("sr_dtype") is not None:
            raise ValueError(
                "The system is always summed and solved in double precision, so sr_dtype has no "
                "effect. jacobian_dtype sets the precision of the stored derivatives."
            )
        super().__init__(*args, use_ntk=True, on_the_fly=True, **kwargs)
        self._jacobian_dtype = jacobian_dtype
        if self.momentum is not None:
            self._old_updates = jax.tree.map(jnp.zeros_like, self.state.parameters)

    def _update_statistics(self, statistics, values):
        """Keep the statistics of this step, and the moving average that ``VMC_SR`` logs next to them.

        The average takes the ``values``, whose plain mean is the energy.
        """
        self._loss_stats = statistics
        decay = self._mcmc_convergence_diagnostics_ema_decay
        if decay is None:
            return
        old = self._loss_stats_online
        self._loss_stats_online = online_statistics(
            values,
            old_estimator=None if old is None or old.n_samples == 0 else old,
            decay=decay,
            max_lag=_MCMC_DIAGNOSTICS_MAX_LAG,
        )

    def _solver_options(self):
        """The arguments of the solution that ``VMC_SR`` defines, at this step."""

        def now(value):
            return value(self.step_count) if callable(value) else value

        return dict(
            diag_shift=now(self.diag_shift),
            solver_fn=self._linear_solver,
            momentum=now(self.momentum),
            old_updates=self._old_updates,
        )
