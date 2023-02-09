from typing import Callable, Tuple, Union
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

import numpy as np

from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree, Array

from .state import MCMixedState
from .state import entropy_grad


# @entropy_grad.dispatch
# def entropy_grad_chunked(
#     vstate: MCMixedState,
#     chunk_size: int,
#     *,
#     mutable: CollectionFilter,
# ):
#     return entropy_grad(vstate, None, mutable=mutable)


@entropy_grad.dispatch
def entropy_grad_chunked(
    vstate: MCMixedState, 
    chunk_size: int,
    *,
    mutable: CollectionFilter = False,
) -> PyTree:

    σσp = vstate.samples
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))

    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    print("σ_shape is=", σ.shape)
    # print("mutable is=", mutable)

    grads, new_model_state = _entropy_grad_chunked(
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        chunk_size,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        σσp,
    )

    if mutable is not False:
        vstate.model_state = new_model_state

    return grads


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _entropy_grad_chunked(
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    chunk_size: int,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    σσp: jnp.ndarray,
) -> Tuple[PyTree, PyTree]:

    n_samples = σσp.shape[0] * mpi.n_nodes
    n_samples_diag = σ.shape[0] * mpi.n_nodes
    print("?mutable is=", mutable)
    if mutable is False:
        vjp_fun_chunked = nkjax.vjp_chunked(
            lambda w, σσp: model_apply_fun({"params": w, **model_state}, σσp),
            parameters,
            σσp,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )

        vjp_fun_diag_chunked = nkjax.vjp_chunked(
            lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ),
            parameters,
            σ,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )

        new_model_state = None
    else:
        raise NotImplementedError


    der_logs_ave = vjp_fun_chunked(jnp.ones(n_samples) / n_samples)[0]
    der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag).real / n_samples_diag)[0]

    grads = tree_map(lambda x, y: 2 * (x - y), der_logs_ave, der_logs_diag_ave)

    grads = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        grads,
        parameters,
    )

    return jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state