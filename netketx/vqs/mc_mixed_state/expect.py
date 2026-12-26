"""NetKet's ``expect`` and ``expect_and_grad`` for density operators.

The state chunks its entropy and its gradients by ``chunk_size_entropy`` and
``chunk_size_grad``. The chunk size that NetKet passes applies only to the energy
that ``expect`` measures.
"""

from functools import partial

import jax
import jax.numpy as jnp
from netket.operator import AbstractOperator, DiscreteJaxOperator, DiscreteOperator
from netket.stats import LocalEstimators, Stats
from netket.utils.dispatch import dispatch
from netket.utils.types import PyTree
from netket.vqs import MCState, expect, expect_and_grad
from netket.vqs.mc import check_hilbert, local_estimators

from netketx._batch import in_chunks
from netketx.observable import (
    EnergyEntropyObservable,
    FreeEnergy,
    RenyiEntropy,
    TargetEnergy,
)

from .connected import connected_sum, local_value
from .free_energy_grad import estimate
from .state import MCMixedState


@partial(jax.jit, static_argnames=("kernel", "apply", "is_raw", "chunk_size"))
def _local_estimators(kernel, apply, is_raw, variables, samples, args, chunk_size):
    def evaluate(variables, s, args):
        diagonal = apply(variables, jnp.concatenate((s, s), axis=-1))
        return local_value(*kernel(variables, s, args), diagonal, is_raw)

    batch = samples.reshape(-1, samples.shape[-1])
    values = in_chunks(evaluate, (False, True, False), chunk_size)(
        variables, batch, args
    )
    return values.reshape(samples.shape[:-1])


# A superoperator is a discrete operator too, but on the doubled space.
@local_estimators.dispatch_multi(
    (MCMixedState, DiscreteOperator, None),
    (MCMixedState, DiscreteOperator, int),
)
def _(state, operator, chunk_size):
    rule = None
    if operator.hilbert == state.diagonal.hilbert:
        rule = connected_sum(state.model, operator)
    if rule is None:
        size = type(chunk_size)
        generic = local_estimators.invoke(MCState, AbstractOperator, size)
        return generic(state, operator, chunk_size)
    kernel, args = rule
    values = _local_estimators(
        kernel,
        state._apply_fun,
        state.raw,
        state.variables,
        state.diagonal.samples,
        args,
        chunk_size,
    )
    return LocalEstimators(values)


@expect.dispatch
def _(state: MCMixedState, observable: RenyiEntropy, chunk_size: int | None):
    check_hilbert(state.diagonal.hilbert, observable.hilbert)
    return state.entropy()[0]


@expect.dispatch
def _(state: MCMixedState, observable: EnergyEntropyObservable, chunk_size: int | None):
    energy = expect(state, observable.hamiltonian, chunk_size)
    return observable.from_stats(energy, state.entropy()[0])


@dispatch
def energy_and_grad(
    state: MCMixedState, observable: AbstractOperator, *, mutable=None
) -> tuple[Stats, PyTree]:
    """The energy inside ``observable``, if any, and the gradient of ``observable``.

    The gradient of an entropy does not need its value, whose estimator is separate.
    ``expect_and_grad`` also measures the value.
    """
    return state.expect_and_grad_operator(observable, mutable)


@dispatch
def energy_and_grad(  # noqa: F811
    state: MCMixedState, observable: FreeEnergy, *, mutable=None
) -> tuple[Stats, PyTree]:
    return estimate(
        state, observable.hamiltonian, mutable, entropy=True, beta=observable.beta
    )


@dispatch
def energy_and_grad(  # noqa: F811
    state: MCMixedState, observable: TargetEnergy, *, mutable=None
) -> tuple[Stats, PyTree]:
    return estimate(
        state,
        observable.hamiltonian,
        mutable,
        entropy=True,
        beta=observable.lamda**2,
        target=observable.energy,
    )


@dispatch
def energy_and_grad(  # noqa: F811
    state: MCMixedState, observable: RenyiEntropy, *, mutable=None
) -> tuple[None, PyTree]:
    grad = estimate(state, None, mutable, entropy=True)[1]
    return None, jax.tree.map(lambda g: -g, grad)


def _check_covariance(use_covariance):
    if use_covariance is False:
        raise ValueError("Gradients of density operators use the covariance formula.")


# NetKet refuses both types of operators for its own mixed state, so replace both.
@expect_and_grad.dispatch_multi(
    (MCMixedState, DiscreteOperator, int | None),
    (MCMixedState, DiscreteJaxOperator, int | None),
)
def _(state, operator, chunk_size, *, mutable, use_covariance=None):
    _check_covariance(use_covariance)
    if not operator.is_hermitian:
        raise ValueError("Gradients of density operators need a Hermitian operator.")
    return energy_and_grad(state, operator, mutable=mutable)


@expect_and_grad.dispatch
def _(
    state: MCMixedState,
    observable: EnergyEntropyObservable,
    chunk_size: int | None,
    *,
    mutable,
    use_covariance=None,
):
    _check_covariance(use_covariance)
    # Measure first: a mutable model changes its state with the gradient.
    entropy, _ = state.entropy()
    energy, grad = energy_and_grad(state, observable, mutable=mutable)
    return observable.from_stats(energy, entropy), grad


@expect_and_grad.dispatch
def _(
    state: MCMixedState,
    observable: RenyiEntropy,
    chunk_size: int | None,
    *,
    mutable,
    use_covariance=None,
):
    _check_covariance(use_covariance)
    entropy = expect(state, observable, chunk_size)
    _, grad = energy_and_grad(state, observable, mutable=mutable)
    return entropy, grad
