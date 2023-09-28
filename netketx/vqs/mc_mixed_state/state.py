from typing import Optional, Tuple, Union

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter

from netket import jax as nkjax

from netket.stats import Stats
from netket.operator import DiscreteOperator
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from netket.vqs import MCMixedState as MCMixedStateNK
from netket.vqs import MCState

from netket.sampler import Sampler


def apply_diagonal(bare_afun, w, x, *args, **kwargs):
    x = jnp.hstack((x, x))
    return bare_afun(w, x, *args, **kwargs)


class MCMixedState(MCMixedStateNK):
    """A class representing a Monte Carlo mixed state of real parameters."""

    def __init__(
        self,
        sampler,
        model=None,
        *,
        sampler_diag: Optional[Sampler] = None,
        n_samples_diag: Optional[int] = None,
        n_samples_per_rank_diag: Optional[int] = None,
        n_discard_per_chain_diag: Optional[int] = None,
        chunk_size: Optional[int] = None,
        chunk_size_grad: Optional[int] = None,
        chunk_size_entropy: Optional[int] = None,
        seed=None,
        sampler_seed: Optional[int] = None,
        variables=None,
        **kwargs,
    ):
        """Initializes the MCMixedStateRho.

        Args:
            sampler: The sampler.
            model: The model. If not provided, you must provide init_fun and apply_fun.
            sampler_diag: The sampler for the diagonal.
            n_samples_diag: The total number of samples across chains and processes when sampling the diagonal of the density matrix.
            n_samples_per_rank_diag: The total number of samples across chains on one process when sampling the diagonal.
            n_discard_per_chain_diag: Number of discarded samples at the beginning of each monte-carlo chain used when sampling
            the diagonal of the density matrix for observables.
            seed: RNG seed used to generate a set of parameters (only if parameters is not passed). Defaults to a random one.
            sampler_seed: RNG seed used to initialise the sampler. Defaults to a random one.
            variables: Optional PyTree of weights from which to start.
            **kwargs: Additional keyword arguments.
        """
        seed, seed_diag = jax.random.split(nkjax.PRNGKey(seed))
        if sampler_seed is None:
            sampler_seed_diag = None
        else:
            sampler_seed, sampler_seed_diag = jax.random.split(nkjax.PRNGKey(sampler_seed))

        self._diagonal = None

        hilbert_physical = sampler.hilbert.physical

        super().__init__(
            sampler,
            model,
            **kwargs,
            sampler_diag=sampler_diag,
            n_samples_diag=n_samples_diag,
            n_samples_per_rank_diag=n_samples_per_rank_diag,
            n_discard_per_chain_diag=n_discard_per_chain_diag,
            seed=seed,
            sampler_seed=sampler_seed,
            variables=variables,
        )

        self.chunk_size_grad = chunk_size_grad
        self.chunk_size_entropy = chunk_size_entropy

        if sampler_diag is None:
            sampler_diag = sampler.replace(hilbert=hilbert_physical)

        sampler_diag = sampler_diag.replace(machine_pow=1)

        diagonal_apply_fun = nkjax.HashablePartial(apply_diagonal, self._apply_fun)

        for kw in [
            "n_samples",
            "n_discard_per_chain",
        ]:
            if kw in kwargs:
                kwargs.pop(kw)

        self._diagonal = MCState(
            sampler_diag,
            apply_fun=diagonal_apply_fun,
            n_samples=n_samples_diag,
            n_samples_per_rank=n_samples_per_rank_diag,
            n_discard_per_chain=n_discard_per_chain_diag,
            variables=self.variables,
            seed=seed_diag,
            sampler_seed=sampler_seed_diag,
            **kwargs,
        )

    def entropy(self) -> Tuple[Stats, Stats]:
        r"""An estimate of the Renyi-2 entropy.
            For a mixed state $\rho$, this is defined as the negative logarithm of the purity

        Returns:
            An estimation of the Renyi-2 entropy and the purity.
        """

        return entropy(self, self.chunk_size_entropy)

    def purity(self) -> Stats:
        r"""An estimate of the purity
            For a mixed state $\rho$, this is defined as the trace of the density matrix squared

        Returns:
            An estimation of the the purity.
        """

        return purity(self, self.chunk_size_entropy)

    # override to use chunks
    def expect_and_grad_operator(self, Ô: DiscreteOperator, mutable: Optional[CollectionFilter] = None) -> Tuple[Stats, PyTree]:
        r"""Estimates the quantum expectation value and its gradient for a given operator O.

        Args:
            Ô: The operator Ô for which expectation value and gradient are computed.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the quantum expectation value <O>.
        """
        if mutable is None:
            mutable = self.mutable

        return expect_and_grad_operator(self, Ô, self.chunk_size_grad, mutable=mutable)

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

        return expect_and_forces_operator(self, Ô, self.chunk_size_grad, mutable=mutable)

    # override to use chunks
    def entropy_grad(self, mutable: Optional[CollectionFilter] = None) -> Tuple[Stats, PyTree]:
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

        return free_energy_and_grad(self, Ô, beta, self.chunk_size_grad, mutable=mutable)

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

        return finite_energy_and_grad(self, Ô, E, lamda, self.chunk_size_grad, mutable=mutable)

    def __repr__(self):
        return (
            "MCMixedState("
            + f"\n  hilbert = {self.hilbert},"
            + f"\n  sampler = {self.sampler},"
            + f"\n  n_samples = {self.n_samples},"
            + f"\n  n_discard_per_chain = {self.n_discard_per_chain},"
            + f"\n  sampler_state = {self.sampler_state},"
            + f"\n  sampler_diag = {self.sampler_diag},"
            + f"\n  n_samples_diag = {self.n_samples_diag},"
            + f"\n  n_discard_per_chain_diag = {self.n_discard_per_chain_diag},"
            + f"\n  sampler_state_diag = {self.diagonal.sampler_state},"
            + f"\n  n_parameters = {self.n_parameters}),"
            + f"\n  chunk_size = {self.chunk_size}),"
            + f"\n  chunk_size_grad = {self.chunk_size_grad}),"
            + f"\n  chunk_size_entropy = {self.chunk_size_entropy})"
        )


@dispatch.abstract
def purity(vstate: MCMixedState, *args, **kwargs):
    r"""An estimate of the purity
        For a mixed state $\rho$, this is defined as the trace of the density matrix squared

    Returns:
        An estimation of the the purity.
    """


@dispatch.abstract
def entropy(vstate: MCMixedState, *args, **kwargs):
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
                              use_covariance : bool/Literal[True]/Literal[False], * mutable)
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
def entropy_grad(vstate: MCMixedState, *args, mutable: CollectionFilter, **kwargs):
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
