from typing import Callable
from functools import partial
import warnings

import jax
from jax import numpy as jnp

from netket import jax as nkjax
from netket.stats import Stats
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from netket.operator import (
    AbstractOperator,
    DiscreteOperator,
)

from netket.vqs.mc import (
    get_local_kernel,
    get_local_kernel_arguments,
)

from .state import MCMixedStateRho

# from netket.vqs import expect
from . import expect
from . import kernels as kernels_mixed


# Dispatches to select what expect-kernel to use
@dispatch
def get_local_kernel(vstate: MCMixedStateRho, Ô: DiscreteOperator, chunk_size: int):  # noqa: F811
    return kernels_mixed.local_value_op_op_cost_chunked


# If batch_size is None, ignore it and remove it from signature so that we fall back
# to already implemented methods
@expect.dispatch
def expect_nochunking(vstate: MCMixedStateRho, operator: AbstractOperator, chunk_size: None):
    return expect(vstate, operator)


@expect.dispatch
def expect_MCMixedStateRho_operator_chunked(vstate: MCMixedStateRho, Ô: AbstractOperator, chunk_size: int) -> Stats:  # noqa: F811
    print("Using chunked expect")
    σ, args = get_local_kernel_arguments(vstate, Ô)

    local_estimator_fun = get_local_kernel(vstate, Ô, chunk_size)

    return _expect_chunking(
        chunk_size,
        local_estimator_fun,
        vstate._apply_fun,
        vstate.sampler.machine_pow,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )


# if no implementation exists for batched, fall back to unbatched methods.
@expect.dispatch
def expect_fallback(vstate: MCMixedStateRho, operator: AbstractOperator, chunk_size):  # noqa: F811
    warnings.warn(
        f"Ignoring chunk_size={chunk_size} for expect_and_grad method with signature "
        f"({type(vstate)}, {type(operator)}) because no implementation supporting "
        f"chunking for this signature exists."
    )

    return expect(vstate, operator)


# I have doubts about this function,
# log_pdf may not be used in the forward pass of nkjax.expect so the results are correct.
@partial(jax.jit, static_argnums=(0, 1, 2))
def _expect_chunking(
    chunk_size: int,
    local_value_kernel: Callable,
    model_apply_fun: Callable,
    machine_pow: int,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    args: PyTree,
) -> Stats:
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ)

    # def log_pdf(w, σ):
    # return machine_pow * model_apply_fun({"params": w, **model_state}, σ).real

    log_pdf = lambda w, σ: machine_pow * jnp.log(jnp.abs(rho(w, σ)))

    _, Ō_stats = nkjax.expect(
        log_pdf,
        partial(local_value_kernel, rho, chunk_size=chunk_size),
        parameters,
        σ,
        args,
        n_chains=n_chains,
    )

    return Ō_stats
