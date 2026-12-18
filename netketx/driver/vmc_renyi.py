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

from netketx.vqs import MCMixedState, MCMixedStateRho


class VMC_Renyi(AbstractOptimizationDriver):
    """
    VMC_Renyi is a Variational Monte Carlo driver for optimizing mixed states
    using the Renyi entropy. This class extends the AbstractOptimizationDriver class
    and is designed to handle various optimization scenarios depending
    on the selected mode, such as optimizing the energy, entropy, or free energy.
    Additionally, this class supports monitoring of the entropy and free energy
    during the optimization process.

    Constructor Parameters:
        hamiltonian: The Hamiltonian of the system.
        optimizer: Determines how many optimization steps are performed given the bare energy gradient.
        multiplier: The Renyi parameter beta or lambda.
        Etarget: The target energy value used in finite energy mode.
        energy_mode: If True, the driver optimizes the energy.
        entropy_mode: If True, the driver optimizes the entropy.
        beta_mode: If True, the driver optimizes the free energy with respect to beta.
        lamda_mode: If True, the driver optimizes the finite free energy with respect to lambda.
        monitor_entropy: If True, the driver monitors the entropy during optimization.
        monitor_free_energy: If True, the driver monitors the free energy during optimization in beta mode.
        monitor_finite_energy: If True, the driver monitors the finite free energy during optimization in lambda mode.
        variational_state: The variational state that is being optimized.
        preconditioner: Callable applied to the loss gradient before the optimizer.
        callbacks: Persistent NetKet callbacks saved with the driver.

    Attributes:
        energy: Returns MCMC statistics for the expectation value of observables in the current state of the driver.
        preconditioner: The preconditioner used to modify the gradient.
    """

    _ham: DiscreteOperator = struct.field(pytree_node=False, serialize=False)
    _preconditioner: PreconditionerT = struct.field(pytree_node=False, serialize=False)
    _mode: str = struct.field(pytree_node=False)
    _monitor_entropy: bool = struct.field(pytree_node=False)
    _monitor_free_energy: bool = struct.field(pytree_node=False)
    _monitor_finite_energy: bool = struct.field(pytree_node=False)
    _multiplier: float
    _Etarget: float | None
    _energy_stats: Stats | None = struct.field(serialize=False, default=None)
    _entropy_stats: Stats | None = struct.field(serialize=False, default=None)
    _loss_grad: PyTree = struct.field(serialize=False, default=None)

    def __init__(
        self,
        hamiltonian: DiscreteOperator,
        optimizer: Optimizer,
        *args,
        multiplier: float | int = 0.0,
        Etarget: float | int | None = None,
        energy_mode: bool = False,
        entropy_mode: bool = False,
        beta_mode: bool = False,
        lamda_mode: bool = False,
        monitor_entropy: bool = False,
        monitor_free_energy: bool = False,
        monitor_finite_energy: bool = False,
        variational_state: MCMixedState | MCMixedStateRho | None = None,
        preconditioner: PreconditionerT | None = identity_preconditioner,
        callbacks=(),
        **kwargs,
    ):
        if variational_state is None:
            variational_state = MCMixedState(*args, **kwargs)

        if beta_mode:
            self._mode = "beta"
        elif lamda_mode:
            self._mode = "lamda"
        elif entropy_mode:
            self._mode = "entropy"
        elif energy_mode:
            self._mode = "energy"
        else:
            raise ValueError(
                "Select beta_mode, lamda_mode, entropy_mode or energy_mode."
            )

        self._monitor_free_energy = monitor_free_energy
        self._monitor_finite_energy = monitor_finite_energy
        self._monitor_entropy = monitor_entropy

        loss_name = "Entropy" if entropy_mode else "Energy"
        if monitor_free_energy or monitor_finite_energy:
            loss_name = "FreeEnergy"
        super().__init__(
            variational_state,
            optimizer,
            minimized_quantity_name=loss_name,
            callbacks=callbacks,
        )
        self._ham = hamiltonian.collect()
        self.preconditioner = preconditioner
        self._multiplier = multiplier
        self._Etarget = Etarget

    def compute_loss_and_update(self):
        """Return sampled statistics and the preconditioned VMC gradient."""
        self.state.reset()

        mode = self._mode
        if mode == "beta":
            self._loss_stats, self._loss_grad = self.state.free_energy_and_grad(
                self._ham, self._multiplier
            )
            self._energy_stats = self._loss_stats
        elif mode == "lamda":
            self._loss_stats, self._loss_grad = self.state.finite_energy_and_grad(
                self._ham, self._Etarget, self._multiplier
            )
            self._energy_stats = self._loss_stats
        elif mode == "entropy":
            self._loss_grad = self.state.entropy_grad()
        elif mode == "energy":
            self._loss_stats, self._loss_grad = self.state.expect_and_grad_operator(
                self._ham
            )
            self._energy_stats = self._loss_stats

        if self._monitor_entropy and mode == "entropy":
            self._entropy_stats, _ = self.state.entropy()
            self._loss_stats = self._entropy_stats
        elif self._monitor_free_energy and mode == "beta":
            self._entropy_stats, _ = self.state.entropy()
            self._loss_stats = (
                self._multiplier * self._loss_stats.mean - self._entropy_stats.mean
            ).real
        elif self._monitor_finite_energy and mode == "lamda":
            self._entropy_stats, _ = self.state.entropy()
            self._loss_stats = (
                (self._multiplier**2) / 2 * (self._loss_stats.mean - self._Etarget) ** 2
                - self._entropy_stats.mean
            ).real

        update = self.preconditioner(self.state, self._loss_grad, self.step_count)
        self._dp = tree_cast(update, self.state.parameters)
        return self._loss_stats, self._dp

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
    def energy(self) -> Stats:
        """
        Return MCMC statistics for the expectation value of observables in the
        current state of the driver.
        """
        return self._energy_stats

    def __repr__(self):
        return f"VMC_Renyi(\n  step_count = {self.step_count},\n  state = {self.state})"

    def _log_additional_data(self, log_dict):
        super()._log_additional_data(log_dict)
        acceptance = getattr(self.state.diagonal.sampler_state, "acceptance", None)
        if acceptance is not None:
            log_dict["acceptance_diag"] = acceptance
        if (
            self._monitor_entropy
            or self._monitor_free_energy
            or self._monitor_finite_energy
        ):
            log_dict["Entropy"] = self._entropy_stats

        if self._mode in ["beta", "lamda"]:
            log_dict["Energy"] = self._energy_stats


@get_forward_operator.dispatch
def _forward_operator(driver: VMC_Renyi):
    return driver._ham
