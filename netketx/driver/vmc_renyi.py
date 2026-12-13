from netket.utils import struct
from netket.utils.types import PyTree, Optimizer
from netket.operator import DiscreteOperator
from netket.stats import Stats
from netketx.vqs import MCMixedState
from netketx.vqs import MCMixedStateRho

from netket.optimizer import (
    identity_preconditioner,
    PreconditionerT,
)

from netket.jax import tree_cast

from netket.driver import AbstractOptimizationDriver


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
        preconditioner: Determines which preconditioner to use for the loss gradient.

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
    _energy_stats: Stats | None = None
    _entropy_stats: Stats | None = None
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
        **kwargs,
    ):
        """
        Initializes the driver class.
        Args:
            hamiltonian: The Hamiltonian of the system.
            optimizer: Determines how optimization steps are performed given the
                bare energy gradient.

            variational_state: The variational state that is being optimized.
            preconditioner: Determines which preconditioner to use for the loss gradient.
                This must be a tuple of `(object, solver)` as documented in the section
                `preconditioners` in the documentation. The standard preconditioner
                included with NetKet is Stochastic Reconfiguration. By default, no
                preconditioner is used and the bare gradient is passed to the optimizer.

        """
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
            raise ValueError("Select beta_mode, lamda_mode, entropy_mode or energy_mode.")

        self._monitor_free_energy = monitor_free_energy
        self._monitor_finite_energy = monitor_finite_energy
        self._monitor_entropy = monitor_entropy

        minimized_quantity_name = (
            "FreeEnergy"
            if self._monitor_free_energy
            else "FreeEnergy" if self._monitor_finite_energy else "Entropy" if entropy_mode else "Energy"
        )

        super().__init__(variational_state, optimizer, minimized_quantity_name=minimized_quantity_name)

        self._ham = hamiltonian.collect()  # type: DiscreteOperator

        self.preconditioner = preconditioner

        self._multiplier = multiplier
        self._Etarget = Etarget

    def compute_loss_and_update(self):
        """Return sampled statistics and the preconditioned VMC gradient."""
        self.state.reset()

        mode = self._mode
        if mode == "beta":
            self._loss_stats, self._loss_grad = self.state.free_energy_and_grad(self._ham, self._multiplier)
            self._energy_stats = self._loss_stats
        elif mode == "lamda":
            self._loss_stats, self._loss_grad = self.state.finite_energy_and_grad(self._ham, self._Etarget, self._multiplier)
            self._energy_stats = self._loss_stats
        elif mode == "entropy":
            self._loss_grad = self.state.entropy_grad()
        elif mode == "energy":
            self._loss_stats, self._loss_grad = self.state.expect_and_grad_operator(self._ham)
            self._energy_stats = self._loss_stats

        if self._monitor_entropy and mode == "entropy":
            self._entropy_stats, _ = self.state.entropy()
            self._loss_stats = self._entropy_stats
        elif self._monitor_free_energy and mode == "beta":
            self._entropy_stats, _ = self.state.entropy()
            self._loss_stats = (self._multiplier * self._loss_stats.mean - self._entropy_stats.mean).real
        elif self._monitor_finite_energy and mode == "lamda":
            self._entropy_stats, _ = self.state.entropy()
            self._loss_stats = ((self._multiplier**2) / 2 * (self._loss_stats.mean - self._Etarget) ** 2 - self._entropy_stats.mean).real

        # if it's the identity it does self._dp = self._loss_grad
        self._dp = self.preconditioner(self.state, self._loss_grad, self.step_count)

        # If parameters are real, then take only real part of the gradient (if it's complex)
        self._dp = tree_cast(self._dp, self.state.parameters)

        return self._loss_stats, self._dp

    @property
    def preconditioner(self):
        """
        The preconditioner used to modify the gradient.

        This is a function with the following signature

        .. code-block:: python

            precondtioner(vstate: VariationalState,
                        grad: PyTree,
                        step: Scalar | None = None)

        Where the first argument is a variational state, the second argument
        is the PyTree of the gradient to precondition and the last optional
        argument is the step, used to change some parameters along the
        optimisation.

        Often, this is taken to be :func:`nk.optimizer.SR`. If it is set to
        `None`, then the identity is used.
        """
        return self._preconditioner

    @preconditioner.setter
    def preconditioner(self, val: PreconditionerT | None):
        if val is None:
            val = identity_preconditioner

        self._preconditioner = val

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
        """
        Method to be implemented in sub-classes of AbstractOptimizationDriver to
        log additional data at every step.
        This method is called at every iteration when executing with `run`.
        Args:
            `log_dict`: The dictionary containing all logged data. It must be
                modified in-place adding new keys.

        Returns:
            Nothing. The log dictionary should be modified in place.
        """
        if self._monitor_entropy or self._monitor_free_energy or self._monitor_finite_energy:
            log_dict["Entropy"] = self._entropy_stats

        if self._mode in ["beta", "lamda"]:
            log_dict["Energy"] = self._energy_stats
