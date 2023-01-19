from functools import partial
from typing import Any, Callable, Dict, Optional, Tuple, Union

from netket.stats import Stats, statistics as mpi_statistics
from netket.operator import DiscreteOperator
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from flax.core.scope import CollectionFilter

from netket.vqs import MCMixedState as MCMixedStateNK

# from netketx.vqs.base import entropy_sample
# from netketx.vqs.mc_mixed_state import entropy_sample

# from . import entropy_sample
# from . import purity_sample

# from . import entropy_and_grad
# from . import entropy_grad
# from . import free_energy_and_grad
# from . import finite_energy_and_grad

# from . import expect_and_grad
# from . import expect_and_forces_operator
# from . import expect_and_grad_operator


class MCMixedState(MCMixedStateNK):
    def entropy_sample(self) -> Tuple[Stats, Stats]:
        r"""An estimate of the Renyi-2 entropy.
            For a mixed state $\rho$, this is defined as the negative logarithm of the purity

        Returns:
            An estimation of the Renyi-2 entropy and the purity.
        """

        return entropy_sample(self, self.chunk_size)

    def purity_sample(self) -> Stats:
        r"""An estimate of the purity
            For a mixed state $\rho$, this is defined as the trace of the density matrix squared

        Returns:
            An estimation of the the purity.
        """

        return purity_sample(self, self.chunk_size)

    # override to use chunks
    def expect_and_grad_operator(
        self, 
        Ô: DiscreteOperator, 
        mutable: Optional[CollectionFilter] = None
    ) -> Tuple[Stats, PyTree]:
        r"""Estimates the quantum expectation value and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the quantum expectation value <O>.
        """
        if mutable is None:
            mutable = self.mutable

        return expect_and_grad_operator(self, Ô, self.chunk_size, mutable=mutable)

    # override to use chunks
    def expect_and_forces_operator(
        self, 
        Ô: DiscreteOperator,
        mutable: Optional[CollectionFilter] = None,
    ) -> Tuple[Stats, PyTree]:
        r"""Estimates the quantum expectation value and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the quantum expectation value <O>.
        """
        if mutable is None:
            mutable = self.mutable

        return expect_and_forces_operator(self, Ô, self.chunk_size, mutable=mutable)

    # override to use chunks
    def entropy_grad(
        self, 
        mutable: Optional[CollectionFilter] = None
    ) -> Tuple[Stats, PyTree]:
        r"""Estimates the gradients of the Renyi-2 entropy

        Returns:
            An estimate of the gradient of the Renyi-2 entropy.
        """
        if mutable is None:
            mutable = self.mutable

        return entropy_grad(self, self.chunk_size, mutable=mutable)

    # override to use chunks
    def free_energy_and_grad(
        self, 
        Ô: DiscreteOperator, 
        beta: Union[float, int],
        mutable: Optional[CollectionFilter] = None,
    ) -> Tuple[Stats, PyTree]:
        r"""Estimates the free energy and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the free energy.
        """
        if mutable is None:
            mutable = self.mutable

        return free_energy_and_grad(self, Ô, beta, self.chunk_size, mutable=mutable)

    # override to use chunks
    def finite_energy_and_grad(
        self, 
        Ô: DiscreteOperator, 
        E: Union[float, int], 
        lamda: Union[float, int],
        mutable: Optional[CollectionFilter] = None,
    ) -> Tuple[Stats, PyTree]:
        r"""Estimates the finite energy and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the finite  energy.
        """
        if mutable is None:
            mutable = self.mutable

        return finite_energy_and_grad(self, Ô, E, lamda, self.chunk_size, mutable=mutable)



@dispatch.abstract
def purity_sample(vstate: MCMixedState, *args, **kwargs):
    r"""An estimate of the purity
        For a mixed state $\rho$, this is defined as the trace of the density matrix squared

    Returns:
        An estimation of the the purity.
    """


@dispatch.abstract
def entropy_sample(vstate: MCMixedState, *args, **kwargs):
    r"""An estimate of the Renyi-2 entropy.
        For a mixed state $\rho$, this is defined as the negative logarithm of the purity

    Returns:
        An estimation of the Renyi-2 entropy and the purity.
    """



@dispatch.abstract
def expect_and_forces_operator(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the quantum expectation value and corresponding force vector for a given operator O.

    See `VariationalState.expect_and_forces` docstring for more information.

    Additional Information:
        To implement `vstate.expect` for a custom operator, implement
        the multiple-dispatch (plum-dispatc) based method according to the signature below.

        .. code:

            @nk.vqs.expect_and_forces.register
            expect_and_forces(vstate : VStateType, operator: OperatorType,
                              use_covariance : bool/TrueT/FalseT, * mutable)
                return ...
    """

@dispatch.abstract
def expect_and_grad_operator(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the quantum expectation value and corresponding gradient vector for a given operator O.

    See `VariationalState.expect_and_grad_operator` docstring for more information.
    """

@dispatch.abstract
def entropy_grad(
    vstate: MCMixedState, 
    *args, 
    mutable: CollectionFilter,
    **kwargs
):
    r"""Estimates the gradients of the Renyi-2 entropy

    See `VariationalState.entropy_grad` docstring for more information.
    """

@dispatch.abstract
def free_energy_and_grad(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    beta: Union[float, int],
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the free energy and its gradient for a given operator O.

    See `VariationalState.free_energy_and_grad` docstring for more information.
    """

@dispatch.abstract
def finite_energy_and_grad(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    E: Union[float, int],
    lamda: Union[float, int],
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the finite energy and its gradient for a given operator O.

    See `VariationalState.finite_energy_and_grad` docstring for more information.
    """