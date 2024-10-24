from functools import partial
from typing import Literal
from collections.abc import Callable

import jax
from jax import numpy as jnp
from flax.core.scope import CollectionFilter, DenyList  # noqa: F401

from netket import jax as nkjax
from netket import config
from netket.stats import Stats
from netket.utils import mpi
from netket.utils.types import PyTree


from netket.operator import (
    AbstractOperator,
    DiscreteOperator,
    Squared,
)

from netket.vqs import expect_and_grad, expect_and_forces
from netket.vqs.mc import get_local_kernel, get_local_kernel_arguments

from .state import MCStatePsi


# Implementation of expect_and_grad for `use_covariance == True` (due to the Literal[True]
# type in the signature).` This case is equivalent to the composition of the
# `expect_and_forces` and `_force_to_grad` functions.
@expect_and_grad.dispatch
def expect_and_grad_covariance(
    vstate: MCStatePsi,
    Ô: AbstractOperator,
    use_covariance: Literal[True],
    *,
    mutable: CollectionFilter,
) -> tuple[Stats, PyTree]:
    Ō, Ō_grad = expect_and_forces(vstate, Ô, mutable=mutable)
    Ō_grad = _force_to_grad(Ō_grad, vstate.parameters)
    return Ō, Ō_grad


@jax.jit
def _force_to_grad(Ō_grad, parameters):
    """
    Converts the forces vector F_k = cov(O_k, E_loc) to the observable gradient.
    In case of a complex target (which we assume to correspond to a holomorphic
    parametrization), this is the identity. For real-valued parameters, the gradient
    is 2 Re[F].
    """
    Ō_grad = jax.tree_util.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else 2 * x.real).astype(target.dtype),
        Ō_grad,
        parameters,
    )
    return Ō_grad


# The following was left unchanged from logpsi to psi
# Specialized dispatch rule for pure states with squared operators as well as general operators
# with use_covariance == False (experimental).
@expect_and_grad.dispatch_multi(
    (MCStatePsi, Squared[DiscreteOperator], Literal[False]),
    (MCStatePsi, Squared[AbstractOperator], Literal[False]),
    (MCStatePsi, AbstractOperator, Literal[False]),
)
def expect_and_grad_nonhermitian(
    vstate,
    Ô,
    use_covariance,
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> tuple[Stats, PyTree]:
    if not isinstance(Ô, Squared) and not config.netket_experimental:
        raise RuntimeError(
            """
            Computing the gradient of non hermitian operator is an
            experimental feature under development and is known not to
            return wrong values sometimes.

            If you want to debug it, set the environment variable
            NETKET_EXPERIMENTAL=1
            """
        )

    σ, args = get_local_kernel_arguments(vstate, Ô)

    local_estimator_fun = get_local_kernel(vstate, Ô)

    Ō, Ō_grad, new_model_state = grad_expect_operator_kernel(
        local_estimator_fun,
        vstate._apply_fun,
        mutable,
        vstate.sampler.machine_pow,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )

    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad


@partial(jax.jit, static_argnums=(0, 1, 2))
def grad_expect_operator_kernel(
    local_value_kernel: Callable,
    model_apply_fun: Callable,
    mutable: CollectionFilter,
    machine_pow: int,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> tuple[PyTree, PyTree, Stats]:
    # Reshape σ if needed
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    is_mutable = mutable is not False
    logpsi = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    # I have doubts about the following line
    # log_pdf = lambda w, σ: machine_pow * model_apply_fun({"params": w, **model_state}, σ).real
    # it should be related to the absolute values of the wavefunction as something like
    log_pdf = lambda w, σ: machine_pow * jnp.log(jnp.abs(model_apply_fun({"params": w, **model_state}, σ)))

    def expect_closure_pars(pars):
        return nkjax.expect(
            log_pdf,
            partial(local_value_kernel, logpsi),
            pars,
            σ,
            local_value_args,
            n_chains=n_chains,
        )

    Ō, Ō_pb, Ō_stats = nkjax.vjp(expect_closure_pars, parameters, has_aux=True, conjugate=True)
    Ō_pars_grad = Ō_pb(jnp.ones_like(Ō))[0]

    # Adjust the gradient for real and complex parameters
    Ō_pars_grad = jax.tree_util.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        Ō_pars_grad,
        parameters,
    )

    Ō_pars_grad, _ = mpi.mpi_sum_jax(Ō_pars_grad)

    if is_mutable:
        raise NotImplementedError("gradient of non-hermitian operators over mutable models " "is not yet implemented.")
    new_model_state = None

    return (
        Ō_stats,
        Ō_pars_grad,
        new_model_state,
    )
