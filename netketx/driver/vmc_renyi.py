from typing import Optional
import jax
import jax.numpy as jnp

from inspect import signature

from netket.utils.types import PyTree
from netket.operator import DiscreteOperator
from netket.stats import Stats

# from netket.vqs import MCMixedState
from netketx.vqs import MCMixedState

from netket.optimizer import (
    identity_preconditioner,
    PreconditionerT,
    _DeprecatedPreconditionerSignature,
)

from netket.driver.vmc_common import info
from netket.driver.abstract_variational_driver import AbstractVariationalDriver


class VMC_Renyi(AbstractVariationalDriver):
    """
    Variational Monte Carlo driver for a mixed state
    """

    def __init__(
        self,
        hamiltonian: DiscreteOperator,
        optimizer,
        *args,
        multiplier=None,
        Etarget=None,
        energy_mode=False,
        entropy_mode=False,
        beta_mode=False,
        lamda_mode=False,
        monitor_entropy=False,
        monitor_free_energy=False,
        monitor_finite_energy=False,
        variational_state: MCMixedState = None,
        preconditioner: PreconditionerT = identity_preconditioner,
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

        self._energy_mode = energy_mode
        self._entropy_mode = entropy_mode
        self._beta_mode = beta_mode
        self._lamda_mode = lamda_mode

        self._monitor_free_energy = monitor_free_energy
        self._monitor_finite_energy = monitor_finite_energy
        self._monitor_entropy = monitor_entropy

        if self._monitor_free_energy:
            super().__init__(
                variational_state, optimizer, minimized_quantity_name="FreeEnergy(Beta)"
            )
        elif self._monitor_finite_energy:
            super().__init__(
                variational_state,
                optimizer,
                minimized_quantity_name="FreeEnergy(Lambda)",
            )
        elif self._entropy_mode:
            super().__init__(
                variational_state, optimizer, minimized_quantity_name="Entropy"
            )
        else:
            super().__init__(
                variational_state, optimizer, minimized_quantity_name="Energy"
            )

        self._ham = hamiltonian.collect()  # type: DiscreteOperator

        self.preconditioner = preconditioner

        self._dp = None  # type: PyTree
        self._S = None
        self._sr_info = None
        self._multiplier = multiplier

        self._Etarget = Etarget
        self._entropy_stats = 0

    def _forward_and_backward(self):
        """
        Performs a number of VMC optimization steps.
        Args:
            n_steps (int): Number of steps to perform.
        """

        self.state.reset()

        if self._beta_mode:
            # beta mode
            # by default this function returns the *energy* as _loss_stats, not the *free energy(Beta)* (F=beta*H-S)
            self._loss_stats, self._loss_grad = self.state.free_energy_and_grad(
                self._ham, self._multiplier
            )
            if self._monitor_entropy:
                self._entropy_stats, _ = self.state.entropy_sample()
                self._loss_stats = self._entropy_stats
            elif self._monitor_free_energy:
                self._entropy_stats, _ = self.state.entropy_sample()
                self._loss_stats = (
                    self._multiplier * self._loss_stats.mean - self._entropy_stats.mean
                ).real
        elif self._lamda_mode:
            # lambda mode
            # by default this function returns the *energy* as _loss_stats, not the *free energy(Lamda)
            self._loss_stats, self._loss_grad = self.state.finite_energy_and_grad(
                self._ham, self._E, self._multiplier
            )
            if self._monitor_entropy:
                self._entropy_stats, _ = self.state.entropy_sample()
                self._loss_stats = self._entropy_stats
            elif self._monitor_finite_energy:
                self._entropy_stats, _ = self.state.entropy_sample()
                self._loss_stats = (
                    (self._multiplier**2) / 2 * (self._loss_stats.mean - self._E) ** 2
                    - self._entropy_stats.mean
                ).real
        elif self._entropy_mode:
            # log purity minimization/entropy maximization
            self._loss_grad = self.state.entropy_and_grad()
            if self._monitor_entropy:
                self._entropy_stats, _ = self.state.entropy_sample()
                self._loss_stats = self._entropy_stats
        elif self._energy_mode:
            # energy minimization
            self._loss_stats, self._loss_grad = self.state.expect_and_grad_operator(
                self._ham
            )
        else:
            print("Error: No mode is selected!")

        # if real!!!
        # self._loss_grad = jnp.real(self._loss_grad)+0j

        # if it's the identity it does
        # self._dp = self._loss_grad
        self._dp = self.preconditioner(self.state, self._loss_grad, self.step_count)

        # If parameters are real, then take only real part of the gradient (if it's complex)
        self._dp = jax.tree_map(
            lambda x, target: (x if jnp.iscomplexobj(target) else x.real),
            self._dp,
            self.state.parameters,
        )

        return self._dp

    @property
    def preconditioner(self):
        """
        The preconditioner used to modify the gradient.

        This is a function with the following signature

        .. code-block:: python

            precondtioner(vstate: VariationalState,
                        grad: PyTree,
                        step: Optional[Scalar] = None)

        Where the first argument is a variational state, the second argument
        is the PyTree of the gradient to precondition and the last optional
        argument is the step, used to change some parameters along the
        optimisation.

        Often, this is taken to be :func:`nk.optimizer.SR`. If it is set to
        `None`, then the identity is used.
        """
        return self._preconditioner

    @preconditioner.setter
    def preconditioner(self, val: Optional[PreconditionerT]):
        if val is None:
            val = identity_preconditioner

        if len(signature(val).parameters) == 2:
            val = _DeprecatedPreconditionerSignature(val)

        self._preconditioner = val

    @property
    def energy(self) -> Stats:
        """
        Return MCMC statistics for the expectation value of observables in the
        current state of the driver.
        """
        return self._loss_stats

    def __repr__(self):
        return (
            "Vmc("
            + f"\n  step_count = {self.step_count},"
            + f"\n  state = {self.state})"
        )

    def info(self, depth=0):

        if self._beta_mode:
            lines = [
                "{}: {}".format(name, info(obj, depth=depth + 1))
                for name, obj in [
                    ("Hamiltonian    ", self._ham),
                    ("multiplier     ", self._multiplier),
                    ("Optimizer      ", self._optimizer),
                    ("Preconditioner ", self.preconditioner),
                    ("State          ", self.state),
                ]
            ]
        elif self._lamda_mode:
            lines = [
                "{}: {}".format(name, info(obj, depth=depth + 1))
                for name, obj in [
                    ("Hamiltonian    ", self._ham),
                    ("multiplier     ", self._multiplier),
                    ("Etarget        ", self._Etarget),
                    ("Optimizer      ", self._optimizer),
                    ("Preconditioner ", self.preconditioner),
                    ("State          ", self.state),
                ]
            ]
        elif self._entropy_mode:
            lines = [
                "{}: {}".format(name, info(obj, depth=depth + 1))
                for name, obj in [
                    ("Hamiltonian    ", self._ham),
                    ("Optimizer      ", self._optimizer),
                    ("Preconditioner ", self.preconditioner),
                    ("State          ", self.state),
                ]
            ]
        else:
            # energy mode
            lines = [
                "{}: {}".format(name, info(obj, depth=depth + 1))
                for name, obj in [
                    ("Hamiltonian    ", self._ham),
                    ("Optimizer      ", self._optimizer),
                    ("Preconditioner ", self.preconditioner),
                    ("State          ", self.state),
                ]
            ]
        return "\n{}".format(" " * 3 * (depth + 1)).join([str(self)] + lines)

    def _log_additional_data(self, log_dict, step):
        """
        Method to be implemented in sub-classes of AbstractVariationalDriver to
        log additional data at every step.
        This method is called at every iteration when executing with `run`.
        Args:
            `log_dict`: The dictionary containing all logged data. It must be
                modified in-place adding new keys.
            `step`: the current step number.
        Returns:
            Nothing. The log dictionary should be modified in place.
        """
        log_dict["Entropy"] = self._entropy_stats
