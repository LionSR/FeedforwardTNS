from functools import partial
from collections.abc import Callable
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
    DiscreteJaxOperator,
    ContinuousOperator,
    Squared,
)

from netket.vqs import expect
from netket.vqs.mc import (
    get_local_kernel,
    get_local_kernel_arguments,
)

from .state import MCStatePsi
from . import kernels


# Dispatches to select what expect-kernel to use
@dispatch
def get_local_kernel(vstate: MCStatePsi, Ô: Squared, chunk_size: int):  # noqa: F811
    return kernels.local_value_squared_kernel_chunked


@dispatch
def get_local_kernel(vstate: MCStatePsi, Ô: DiscreteOperator, chunk_size: int):  # noqa: F811
    return kernels.local_value_kernel_chunked


@dispatch
def get_local_kernel(vstate: MCStatePsi, Ô: DiscreteJaxOperator, chunk_size: int):  # noqa: F811  # noqa: F811
    return kernels.local_value_kernel_jax_chunked


def _local_continuous_kernel(kernel, logpsi, pars, σ, args, *, chunk_size=None):
    def _kernel(σ):
        return kernel(logpsi, pars, σ, args)

    return nkjax.apply_chunked(_kernel, in_axes=0, chunk_size=chunk_size)(σ)


@dispatch
def get_local_kernel(vstate: MCStatePsi, Ô: ContinuousOperator, chunk_size: int):  # noqa: F811
    return nkjax.HashablePartial(_local_continuous_kernel, Ô._expect_kernel)


# If batch_size is None, ignore it and remove it from signature so that we fall back
# to already implemented methods
@expect.dispatch
def expect_chunking_unspecified(vstate: MCStatePsi, operator: AbstractOperator):
    return expect(vstate, operator, None)


# if no implementation exists for batched, fall back to unbatched methods.
@expect.dispatch(precedence=-10)
def expect_fallback(
    vstate: MCStatePsi, operator: AbstractOperator, chunk_size: int | tuple
):  # noqa: F811
    warnings.warn(
        f"Ignoring chunk_size={chunk_size} for expect_and_grad method with signature "
        f"({type(vstate)}, {type(operator)}) because no implementation supporting "
        f"chunking for this signature exists."
    )

    return expect(vstate, operator)


@expect.dispatch
def expect_mcstatepsi_operator_chunked(
    vstate: MCStatePsi, Ô: AbstractOperator, chunk_size: int
) -> Stats:  # noqa: F811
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
    # Define psi(w, σ) = <σ|ψ(w)>
    psi = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ)

    # Reshape samples if necessary
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    # def log_pdf(w, σ):
    #     return machine_pow * model_apply_fun({"params": w, **model_state}, σ).real

    log_pdf = lambda w, σ: machine_pow * jnp.log(jnp.abs(model_apply_fun({"params": w, **model_state}, σ)))

    _, Ō_stats = nkjax.expect(
        log_pdf,
        partial(local_value_kernel, psi, chunk_size=chunk_size),
        parameters,
        σ,
        args,
        n_chains=n_chains,
    )

    return Ō_stats
