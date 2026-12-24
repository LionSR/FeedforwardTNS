from netket._src.callbacks.auto_chunk_size import get_forward_operator
from netket.driver import AbstractOptimizationDriver
from netket.jax import tree_cast
from netket.observable import AbstractObservable
from netket.operator import AbstractOperator
from netket.optimizer import (
    PreconditionerT,
    identity_preconditioner,
)
from netket.stats import Stats
from netket.utils import struct
from netket.utils.types import Optimizer, PyTree

from netketx.observable import EnergyEntropyObservable
from netketx.vqs import MCMixedState, energy_and_grad


class VMC_Renyi(AbstractOptimizationDriver):
    """Variational Monte Carlo for density operators.

    ``netket.driver.VMC`` refuses them, because their Hilbert space is doubled.

    It logs the energy. The gradient of an entropy does not need its value, so log
    that only if you want it: ``run(obs={"Entropy": RenyiEntropy(hilbert)})``.

    Args:
        observable: What to minimize: the Hamiltonian for the energy, or for example
            ``FreeEnergy(hamiltonian, beta)`` from :mod:`netketx.observable`. A new
            observable needs a method of ``netketx.vqs.energy_and_grad``. To maximize
            the entropy, pass ``FreeEnergy(hamiltonian, beta=0)``.
        optimizer: Turns the preconditioned gradient into a parameter update.
        variational_state: The mixed state to optimize.
        preconditioner: Callable applied to the loss gradient before the optimizer.
        callbacks: Persistent NetKet callbacks saved with the driver.
    """

    _observable: AbstractObservable = struct.field(pytree_node=False, serialize=False)
    _preconditioner: PreconditionerT = struct.field(pytree_node=False, serialize=False)
    _loss_grad: PyTree = struct.field(serialize=False, default=None)

    def __init__(
        self,
        observable: AbstractObservable,
        optimizer: Optimizer,
        *,
        variational_state: MCMixedState,
        preconditioner: PreconditionerT | None = identity_preconditioner,
        callbacks=(),
    ):
        if observable.hilbert != variational_state.hilbert_physical:
            raise TypeError(
                f"The observable acts on {observable.hilbert}, but the density operator "
                f"on {variational_state.hilbert_physical}."
            )
        super().__init__(
            variational_state,
            optimizer,
            minimized_quantity_name="Energy",
            callbacks=callbacks,
        )
        if isinstance(observable, AbstractOperator):
            observable = observable.collect()
        self._observable = observable
        self.preconditioner = preconditioner

    def __process_deserialization_state__(self, state):
        # Old checkpoints also stored a multiplier and a target energy.
        return {k: v for k, v in state.items() if k not in ("_multiplier", "_Etarget")}

    def compute_loss_and_update(self):
        """Return the energy statistics, if any, and the preconditioned gradient."""
        self.state.reset()
        self._loss_stats, self._loss_grad = energy_and_grad(self.state, self.observable)
        update = self.preconditioner(self.state, self._loss_grad, self.step_count)
        return self._loss_stats, tree_cast(update, self.state.parameters)

    @property
    def observable(self) -> AbstractObservable:
        """What this driver minimizes."""
        return self._observable

    @property
    def preconditioner(self) -> PreconditionerT:
        """Callable (state, gradient, step); None selects the identity."""
        return self._preconditioner

    @preconditioner.setter
    def preconditioner(self, val: PreconditionerT | None):
        self._preconditioner = identity_preconditioner if val is None else val

    @property
    def chunk_size_bwd(self) -> int | None:
        """Chunk of force, entropy and metric; nk.callbacks.AutoChunkSize tunes it."""
        return self.state.chunk_size_grad

    @chunk_size_bwd.setter
    def chunk_size_bwd(self, value: int | None):
        self.state.chunk_size_grad = self.state.chunk_size_entropy = value

    @property
    def energy(self) -> Stats | None:
        """Statistics of the energy at the last step; None for a bare entropy."""
        return self._loss_stats

    def __repr__(self):
        return (
            f"VMC_Renyi(\n  step_count = {self.step_count},"
            f"\n  observable = {self.observable},\n  state = {self.state})"
        )

    def _log_additional_data(self, log_dict):
        super()._log_additional_data(log_dict)
        acceptance = getattr(self.state.diagonal.sampler_state, "acceptance", None)
        if acceptance is not None:
            log_dict["acceptance_diag"] = acceptance


@get_forward_operator.dispatch
def _forward_operator(driver: VMC_Renyi):
    observable = driver.observable
    if isinstance(observable, EnergyEntropyObservable):
        return observable.hamiltonian
    return observable
