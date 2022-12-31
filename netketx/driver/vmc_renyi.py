# Copyright 2021 The NetKet Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Callable, Optional, Tuple

from typing import Optional

import jax
import jax.numpy as jnp

from inspect import signature

from netket.utils.types import PyTree
from netket.operator import AbstractOperator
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

# from netketx.vqs.mc_mixed_state import entropy_sample
from netketx.vqs import entropy_sample

from scipy import sparse
import numpy as np

class VMC_Renyi(AbstractVariationalDriver):
    """
    Variational Monte Carlo driver for a mixed state
    """

    # TODO docstring
    def __init__(
        self,
        hamiltonian: AbstractOperator,
        optimizer,
        expect_and_grad,
        *args,
        invT=None,
        lamda=None,
        E=None,
        entropy_mode=False,
        monitor_entropy=False,
        monitor_free_energy=False,
        monitor_finite_energy=False,
        variational_state=None,
        preconditioner: PreconditionerT = identity_preconditioner,
        use_mask: bool = False,
        **kwargs,
    ):
        """
        Initializes the driver class.
        Args:
            hamiltonian: The Hamiltonian of the system.
            optimizer: Determines how optimization steps are performed given the
                bare energy gradient.
            expect_and_grad: Function that computes the expectation value and the gradient of cost function
            variational_state: The variational state that is being optimized.
            preconditioner: Determines which preconditioner to use for the loss gradient.
                This must be a tuple of `(object, solver)` as documented in the section
                `preconditioners` in the documentation. The standard preconditioner
                included with NetKet is Stochastic Reconfiguration. By default, no
                preconditioner is used and the bare gradient is passed to the optimizer.

        """
        if variational_state is None:
            variational_state = MCMixedState(*args, **kwargs)

        self._entropy_mode = entropy_mode
        self._monitor_free_energy = monitor_free_energy
        self._monitor_finite_energy = monitor_finite_energy
        self._monitor_entropy = monitor_entropy
        if self._monitor_free_energy:
            super().__init__(
                variational_state, optimizer, minimized_quantity_name="FreeEnergy"
            )
        elif self._monitor_finite_energy:
            super().__init__(
                variational_state, optimizer, minimized_quantity_name="FreeEnergy"
            )
        elif self._monitor_entropy:
            super().__init__(
                variational_state, optimizer, minimized_quantity_name="Entropy"
            )
        else:
            super().__init__(
                variational_state, optimizer, minimized_quantity_name="Energy"
            )

        self._ham = hamiltonian.collect()  # type: AbstractOperator

        self.preconditioner = preconditioner

        self._dp = None  # type: PyTree
        self._S = None
        self._sr_info = None
        self._invT = invT
        self._E = E
        self._lamda = lamda
        self._use_mask = use_mask

        self._expect_and_grad = expect_and_grad

    def _forward_and_backward(self):
        """
        Performs a number of VMC optimization steps.
        Args:
            n_steps (int): Number of steps to perform.
        """

        self.state.reset()

        # Compute the local energy estimator and average Energy
        if self._invT is not None:
            # beta mode
            # by default this function returns the *energy*, not the *free energy* (F=beta*H-S)
            self._loss_stats, self._loss_grad = self._expect_and_grad(
                self.state, self._ham, self._invT
            )
            if self._monitor_entropy:
                entropy_stats, _ = entropy_sample(self.state)
                self._loss_stats = entropy_stats
            elif self._monitor_free_energy:
                entropy_stats, _ = entropy_sample(self.state)
                self._loss_stats = (
                    self._invT * self._loss_stats.mean - entropy_stats.mean
                ).real
        elif (self._E is not None) and (self._lamda is not None):
            # lambda mode
            # by default this function returns the *energy*, not the function value of the optimization objective
            self._loss_stats, self._loss_grad = self._expect_and_grad(
                self.state, self._ham, self._E, self._lamda
            )
            if self._monitor_entropy:
                entropy_stats, _ = entropy_sample(self.state)
                self._loss_stats = entropy_stats
            elif self._monitor_finite_energy:
                entropy_stats, _ = entropy_sample(self.state)
                self._loss_stats = (
                    (self._lamda**2) / 2 * (self._loss_stats.mean - self._E) ** 2
                    - entropy_stats.mean
                ).real
        elif self._entropy_mode:
            # log purity minimization/entropy maximization
            self._loss_grad = self._expect_and_grad(self.state)
            if self._monitor_entropy:
                entropy_stats, _ = entropy_sample(self.state)
                self._loss_stats = entropy_stats
        else:
            # default: energy minimization
            self._loss_stats, self._loss_grad = self._expect_and_grad(
                self.state, self._ham
            )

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
        lines = [
            "{}: {}".format(name, info(obj, depth=depth + 1))
            for name, obj in [
                ("Hamiltonian    ", self._ham),
                ("lamda          ", self._lamda),
                ("invT           ", self._invT),
                ("E              ", self._E),
                ("Optimizer      ", self._optimizer),
                ("Preconditioner ", self.preconditioner),
                ("State          ", self.state),
            ]
        ]
        return "\n{}".format(" " * 3 * (depth + 1)).join([str(self)] + lines)
