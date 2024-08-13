from collections.abc import Callable
from functools import partial

import jax
from jax import numpy as jnp

from netket.stats import Stats, statistics as mpi_statistics
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from netket.operator import (
    AbstractOperator,
    DiscreteOperator,
    DiscreteJaxOperator,
)

from netket.vqs.mc import (
    check_hilbert,
    get_local_kernel_arguments,
    get_local_kernel,
)

from .state import MCMixedStateRho

from . import kernels as kernels_mixed


@dispatch
def get_local_kernel_arguments(vstate: MCMixedStateRho, Ô: DiscreteOperator):  # noqa: F811
    """
    Get the local kernel arguments for a given state and operator.
    """
    check_hilbert(vstate.diagonal.hilbert, Ô.hilbert)

    σ = vstate.diagonal.samples
    σp, mels = Ô.get_conn_padded(σ)
    return σ, (σp, mels)


@dispatch
def get_local_kernel(vstate: MCMixedStateRho, Ô: DiscreteOperator):  # noqa: F811
    """
    Get the local kernel for a given state and operator.
    """
    return kernels_mixed.local_value_op_op_cost_batch


@dispatch
def get_local_kernel_arguments(vstate: MCMixedStateRho, Ô: DiscreteJaxOperator):  # noqa: F811
    check_hilbert(vstate.diagonal.hilbert, Ô.hilbert)

    σ = vstate.diagonal.samples
    return σ, Ô


@dispatch
def get_local_kernel(vstate: MCMixedStateRho, Ô: DiscreteJaxOperator):  # noqa: F811
    return kernels_mixed.local_value_op_op_cost_jax


@dispatch
def expect(vstate: MCMixedStateRho, Ô: AbstractOperator) -> Stats:  # noqa: F811
    """
    Standard implementation of expect for an MCState (pure) and a generic operator.
    The dispatch rule is not strictly needed, as everything currently implemented
    in NetKet only defines a custom get_local_kernel_arguments and get_local_kernel.
    However, this makes it easier to override behaviour for an existing operator or define
    a completely arbitrary novel type of operator.
    """
    σ, args = get_local_kernel_arguments(vstate, Ô)

    local_estimator_fun = get_local_kernel(vstate, Ô)

    return _expect(
        local_estimator_fun,
        vstate._apply_fun,
        vstate.sampler.machine_pow,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )


@partial(jax.jit, static_argnums=(0, 1))
def _expect(
    local_value_kernel: Callable,
    model_apply_fun: Callable,
    machine_pow: int,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Stats:
    """
    Compute the expectation value of an operator for a given state.
    """
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    psi = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ)

    L_σ = local_value_kernel(psi, parameters, σ, local_value_args)
    Ō_stats = mpi_statistics(L_σ.reshape((n_chains, -1)))

    return Ō_stats
