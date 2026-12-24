from typing import Any

from netket._src.callbacks.auto_chunk_size import get_forward_operator
from netket.driver import AbstractOptimizationDriver
from netket.jax import tree_cast
from netket.operator import DiscreteOperator
from netket.optimizer import (
    PreconditionerT,
    identity_preconditioner,
)
from netket.stats import Stats
from netket.utils import struct
from netket.utils.types import Optimizer, PyTree

from netketx.vqs import MCMixedState


class VMC_Renyi(AbstractOptimizationDriver):
    """Variational Monte Carlo for density operators.

    Args:
        hamiltonian: The Hamiltonian of the system.
        optimizer: Turns the preconditioned gradient into a parameter update.
        objective: What to minimize, from :mod:`netketx.driver.objectives`, for
            example ``FreeEnergy(beta)``, or any object with the same two methods.
        variational_state: The mixed state to optimize.
        preconditioner: Callable applied to the loss gradient before the optimizer.
        monitor: Also estimate the entropy at every step. The log then has the
            ``Entropy`` and, as ``Loss``, the value of the objective.
        callbacks: Persistent NetKet callbacks saved with the driver.
    """

    _ham: DiscreteOperator = struct.field(pytree_node=False, serialize=False)
    _preconditioner: PreconditionerT = struct.field(pytree_node=False, serialize=False)
    _objective: Any = struct.field(pytree_node=False, serialize=False)
    _monitor: bool = struct.field(pytree_node=False, serialize=False)
    _energy_stats: Stats | None = struct.field(serialize=False, default=None)
    _entropy_stats: Stats | None = struct.field(serialize=False, default=None)
    _loss_grad: PyTree = struct.field(serialize=False, default=None)

    def __init__(
        self,
        hamiltonian: DiscreteOperator,
        optimizer: Optimizer,
        objective,
        *,
        variational_state: MCMixedState,
        preconditioner: PreconditionerT | None = identity_preconditioner,
        monitor: bool = False,
        callbacks=(),
    ):
        super().__init__(
            variational_state,
            optimizer,
            minimized_quantity_name="Loss" if monitor else "Energy",
            callbacks=callbacks,
        )
        self._ham = hamiltonian.collect()
        self._objective = objective
        self._monitor = monitor
        self.preconditioner = preconditioner

    def __process_deserialization_state__(self, state):
        # Checkpoints from before the objectives also stored their two numbers.
        return {k: v for k, v in state.items() if k not in ("_multiplier", "_Etarget")}

    def compute_loss_and_update(self):
        """Return sampled statistics and the preconditioned VMC gradient."""
        self.state.reset()
        self._energy_stats, self._loss_grad = self.objective.gradient(
            self.state, self._ham
        )
        loss = self._energy_stats
        if self._monitor:
            self._entropy_stats, _ = self.state.entropy()
            loss = self.objective.value(self._energy_stats, self._entropy_stats)
        update = self.preconditioner(self.state, self._loss_grad, self.step_count)
        return loss, tree_cast(update, self.state.parameters)

    @property
    def objective(self):
        """What this driver minimizes."""
        return self._objective

    @property
    def preconditioner(self) -> PreconditionerT:
        """Callable (state, gradient, step); None selects the identity."""
        return self._preconditioner

    @preconditioner.setter
    def preconditioner(self, val: PreconditionerT | None):
        self._preconditioner = identity_preconditioner if val is None else val

    @property
    def chunk_size_bwd(self) -> int | None:
        """Chunk of the Rényi force and entropy; nk.callbacks.AutoChunkSize tunes it."""
        return self.state.chunk_size_grad

    @chunk_size_bwd.setter
    def chunk_size_bwd(self, value: int | None):
        self.state.chunk_size_grad = self.state.chunk_size_entropy = value

    @property
    def energy(self) -> Stats | None:
        """Statistics of the energy at the last step; None if it is not measured."""
        return self._energy_stats

    def __repr__(self):
        return (
            f"VMC_Renyi(\n  step_count = {self.step_count},"
            f"\n  objective = {self.objective},\n  state = {self.state})"
        )

    def _log_additional_data(self, log_dict):
        super()._log_additional_data(log_dict)
        acceptance = getattr(self.state.diagonal.sampler_state, "acceptance", None)
        if acceptance is not None:
            log_dict["acceptance_diag"] = acceptance
        if self._monitor:
            log_dict["Entropy"] = self._entropy_stats
            if self._energy_stats is not None:
                log_dict["Energy"] = self._energy_stats


@get_forward_operator.dispatch
def _forward_operator(driver: VMC_Renyi):
    return driver._ham
