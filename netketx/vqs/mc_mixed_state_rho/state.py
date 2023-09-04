from typing import Optional, Tuple, Union

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter

from netket import jax as nkjax
from netketx import nn

from netket.stats import Stats
from netket.operator import DiscreteOperator
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from netket.vqs import MCMixedState as MCMixedStateNK
from netketx.vqs.mc_state_psi import MCStatePsi

# should it be the netketx version?
from netket.sampler import Sampler


def apply_diagonal(bare_afun, w, x, *args, **kwargs):
    x = jnp.hstack((x, x))
    return bare_afun(w, x, *args, **kwargs)


class MCMixedStateRho(MCMixedStateNK):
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

        self.chunk_size = chunk_size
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

        self._diagonal = MCStatePsi(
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
        """Estimates the Renyi-2 entropy.

        Returns:
            An estimation of the Renyi-2 entropy and the purity.
        """
        return entropy(self, self.chunk_size_entropy)

    def purity(self) -> Stats:
        """Estimates the purity.

        Returns:
            An estimation of the the purity.
        """
        return purity(self, self.chunk_size_entropy)

        # override to use chunks

    # def expect(self, Ô: DiscreteOperator) -> Stats:
    #     r"""Estimates the quantum expectation value for a given operator O.
    #         In the case of a pure state $\psi$, this is $<O>= <Psi|O|Psi>/<Psi|Psi>$
    #         otherwise for a mixed state $\rho$, this is $<O> = \Tr[\rho \hat{O}/\Tr[\rho]$.

    #     Args:
    #         Ô: the operator O.

    #     Returns:
    #         An estimation of the quantum expectation value <O>.
    #     """
    #     return expect(self, Ô, self.chunk_size)

    def expect_and_grad_operator(self, Ô: DiscreteOperator, mutable: Optional[CollectionFilter] = None) -> Tuple[Stats, PyTree]:
        """Estimates the quantum expectation value and its gradient for a given operator O.

        Args:
            Ô: The operator for which expectation value and gradient are computed.
            mutable: Name or list of names of mutable arguments.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the quantum expectation value <O>.
        """
        if mutable is None:
            mutable = self.mutable

        return expect_and_grad_operator(self, Ô, self.chunk_size_grad, mutable=mutable)

    def expect_and_forces_operator(
        self,
        Ô: DiscreteOperator,
        mutable: Optional[CollectionFilter] = None,
    ) -> Tuple[Stats, PyTree]:
        """Estimates the quantum expectation value and its gradient for a given operator O.

        Args:
            Ô: The operator for which expectation value and gradient are computed.
            mutable: Name or list of names of mutable arguments.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the quantum expectation value <O>.
        """
        if mutable is None:
            mutable = self.mutable

        return expect_and_forces_operator(self, Ô, self.chunk_size_grad, mutable=mutable)

    def entropy_grad(self, mutable: Optional[CollectionFilter] = None) -> Tuple[Stats, PyTree]:
        """Estimates the gradients of the Renyi-2 entropy.

        Args:
            mutable: Name or list of names of mutable arguments.

        Returns:
            An estimate of the gradient of the Renyi-2 entropy.
        """
        if mutable is None:
            mutable = self.mutable

        return entropy_grad(self, self.chunk_size_grad, mutable=mutable)

    def free_energy_and_grad(
        self,
        Ô: DiscreteOperator,
        beta: Union[float, int],
        mutable: Optional[CollectionFilter] = None,
    ) -> Tuple[Stats, PyTree]:
        """Estimates the free energy and its gradient for a given operator O.

        Args:
            Ô: The operator for which expectation value and gradient are computed.
            beta: The inverse temperature.
            mutable: Name or list of names of mutable arguments.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the free energy.
        """
        if mutable is None:
            mutable = self.mutable

        return free_energy_and_grad(self, Ô, beta, self.chunk_size_grad, mutable=mutable)

    def finite_energy_and_grad(
        self,
        Ô: DiscreteOperator,
        E: Union[float, int],
        lamda: Union[float, int],
        mutable: Optional[CollectionFilter] = None,
    ) -> Tuple[Stats, PyTree]:
        """Estimates the finite energy and its gradient for a given operator O.

        Args:
            Ô: The operator for which expectation value and gradient are computed.
            E: The energy.
            lamda: The Lagrange multiplier.
            mutable: Name or list of names of mutable arguments.

        Returns:
            An estimate of the quantum expectation value <O>.
            An estimate of the gradient of the finite  energy.
        """
        if mutable is None:
            mutable = self.mutable

        return finite_energy_and_grad(self, Ô, E, lamda, self.chunk_size_grad, mutable=mutable)

    def to_matrix(self, normalize: bool = True) -> jnp.ndarray:
        return nn.to_matrix(self.hilbert, self._apply_fun, self.variables, normalize=normalize)

    def to_array(self, normalize: bool = True) -> jnp.ndarray:
        return nn.to_array(
            self.hilbert,
            self._apply_fun,
            self.variables,
            normalize=normalize,
            chunk_size=self.chunk_size,
        )

    def __repr__(self):
        return (
            "MCMixedStateRho("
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
def purity(vstate: MCMixedStateRho, *args, **kwargs):
    """Estimates the purity.

    Args:
        vstate: The variational state.
        *args: Additional arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        An estimation of the the purity.
    """


@dispatch.abstract
def entropy(vstate: MCMixedStateRho, *args, **kwargs):
    """Estimates the Renyi-2 entropy.

    Args:
        vstate: The variational state.
        *args: Additional arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        An estimation of the Renyi-2 entropy and the purity.
    """


@dispatch.abstract
def expect_and_forces_operator(
    vstate: MCMixedStateRho,
    operator: DiscreteOperator,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    """Estimates the quantum expectation value and corresponding force vector for a given operator O.

    Args:
        vstate: The variational state.
        operator: The operator for which expectation value and gradient are computed.
        *args: Additional arguments.
        mutable: Name or list of names of mutable arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        An estimate of the quantum expectation value <O>.
        An estimate of the gradient of the quantum expectation value <O>.
    """


@dispatch.abstract
def expect_and_grad_operator(
    vstate: MCMixedStateRho,
    operator: DiscreteOperator,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    """Estimates the quantum expectation value and corresponding gradient vector for a given operator O.

    Args:
        vstate: The variational state.
        operator: The operator for which expectation value and gradient are computed.
        *args: Additional arguments.
        mutable: Name or list of names of mutable arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        An estimate of the quantum expectation value <O>.
        An estimate of the gradient of the quantum expectation value <O>.
    """


@dispatch.abstract
def entropy_grad(vstate: MCMixedStateRho, *args, mutable: CollectionFilter, **kwargs):
    """Estimates the gradients of the Renyi-2 entropy.

    Args:
        vstate: The variational state.
        *args: Additional arguments.
        mutable: Name or list of names of mutable arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        An estimate of the gradient of the Renyi-2 entropy.
    """


@dispatch.abstract
def free_energy_and_grad(
    vstate: MCMixedStateRho,
    operator: DiscreteOperator,
    beta: Union[float, int],
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    """Estimates the free energy and its gradient for a given operator O.

    Args:
        vstate: The variational state.
        operator: The operator for which expectation value and gradient are computed.
        beta: The inverse temperature.
        *args: Additional arguments.
        mutable: Name or list of names of mutable arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        An estimate of the quantum expectation value <O>.
        An estimate of the gradient of the free energy.
    """


@dispatch.abstract
def finite_energy_and_grad(
    vstate: MCMixedStateRho,
    operator: DiscreteOperator,
    E: Union[float, int],
    lamda: Union[float, int],
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    """Estimates the finite energy and its gradient for a given operator O.

    Args:
        vstate: The variational state.
        operator: The operator for which expectation value and gradient are computed.
        E: The energy.
        lamda: The Lagrange multiplier.
        *args: Additional arguments.
        mutable: Name or list of names of mutable arguments.
        **kwargs: Additional keyword arguments.

    Returns:
        An estimate of the quantum expectation value <O>.
        An estimate of the gradient of the finite energy.
    """
