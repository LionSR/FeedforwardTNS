from typing import Any, Callable, Dict, Optional, Tuple, Union

from netket.stats import Stats
from netket.operator import DiscreteOperator
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from flax.core.scope import CollectionFilter

from netket.vqs import MCMixedState as MCMixedStateNK

import jax
import jax.numpy as jnp
from netket import jax as nkjax
from netket.sampler import Sampler
from netketx.vqs.mc_state_real import MCStateReal

# from netket.vqs.mc_mixed_state import apply_diagonal


def apply_diagonal(bare_afun, w, x, *args, **kwargs):
    x = jnp.hstack((x, x))
    return bare_afun(w, x, *args, **kwargs)


class MCMixedStateReal(MCMixedStateNK):
    def __init__(
        self,
        sampler,
        model=None,
        *,
        sampler_diag: Sampler = None,
        n_samples_diag: int = None,
        n_samples_per_rank_diag: Optional[int] = None,
        n_discard_per_chain_diag: Optional[int] = None,
        seed=None,
        sampler_seed: Optional[int] = None,
        variables=None,
        **kwargs,
    ):
        """
        Constructs the MCMixedState.
        Arguments are the same as :class:`MCState`.

        Arguments:
            sampler: The sampler
            model: (Optional) The model. If not provided, you must provide init_fun and apply_fun.
            n_samples: the total number of samples across chains and processes when sampling (default=1000).
            n_samples_per_rank: the total number of samples across chains on one process when sampling. Cannot be
                specified together with n_samples (default=None).
            n_discard_per_chain: number of discarded samples at the beginning of each monte-carlo chain (default=n_samples/10).
            n_samples_diag: the total number of samples across chains and processes when sampling the diagonal
                of the density matrix (default=1000).
            n_samples_per_rank_diag: the total number of samples across chains on one process when sampling the diagonal.
                Cannot be specified together with `n_samples_diag` (default=None).
            n_discard_per_chain_diag: number of discarded samples at the beginning of each monte-carlo chain used when sampling
                the diagonal of the density matrix for observables (default=n_samples_diag/10).
            parameters: Optional PyTree of weights from which to start.
            seed: rng seed used to generate a set of parameters (only if parameters is not passed). Defaults to a random one.
            sampler_seed: rng seed used to initialise the sampler. Defaults to a random one.
            mutable: Name or list of names of mutable arguments. Use it to specify if the model has a state that can change
                during evaluation, but that should not be optimised. See also flax.linen.module.apply documentation
                (default=False)
            init_fun: Function of the signature f(model, shape, rng_key, dtype) -> Optional_state, parameters used to
                initialise the parameters. Defaults to the standard flax initialiser. Only specify if your network has
                a non-standard init method.
            apply_fun: Function of the signature f(model, variables, σ) that should evaluate the model. Defaults to
                `model.apply(variables, σ)`. specify only if your network has a non-standard apply method.
            training_kwargs: a dict containing the optional keyword arguments to be passed to the apply_fun during training.
                Useful for example when you have a batchnorm layer that constructs the average/mean only during training.

        """

        seed, seed_diag = jax.random.split(nkjax.PRNGKey(seed))
        if sampler_seed is None:
            sampler_seed_diag = None
        else:
            sampler_seed, sampler_seed_diag = jax.random.split(nkjax.PRNGKey(sampler_seed))

        self._diagonal = None

        hilbert_physical = sampler.hilbert.physical

        super().__init__(
            # sampler.hilbert.physical, # important: super() will call MCMixedStateNK, which will call VariationalMixedState
            sampler,
            model,
            **kwargs,
            seed=seed,
            sampler_seed=sampler_seed,
            variables=variables,
        )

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

        self._diagonal = MCStateReal(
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
def purity_sample(vstate: MCMixedStateReal, *args, **kwargs):
    r"""An estimate of the purity
        For a mixed state $\rho$, this is defined as the trace of the density matrix squared

    Returns:
        An estimation of the the purity.
    """


@dispatch.abstract
def entropy_sample(vstate: MCMixedStateReal, *args, **kwargs):
    r"""An estimate of the Renyi-2 entropy.
        For a mixed state $\rho$, this is defined as the negative logarithm of the purity

    Returns:
        An estimation of the Renyi-2 entropy and the purity.
    """


@dispatch.abstract
def expect_and_forces_operator(
    vstate: MCMixedStateReal,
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
    vstate: MCMixedStateReal,
    operator: DiscreteOperator,
    *args,
    mutable: CollectionFilter,
    **kwargs,
):
    r"""Estimates the quantum expectation value and corresponding gradient vector for a given operator O.

    See `VariationalState.expect_and_grad_operator` docstring for more information.
    """


@dispatch.abstract
def entropy_grad(vstate: MCMixedStateReal, *args, mutable: CollectionFilter, **kwargs):
    r"""Estimates the gradients of the Renyi-2 entropy

    See `VariationalState.entropy_grad` docstring for more information.
    """


@dispatch.abstract
def free_energy_and_grad(
    vstate: MCMixedStateReal,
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
    vstate: MCMixedStateReal,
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
