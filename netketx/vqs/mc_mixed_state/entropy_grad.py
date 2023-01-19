from typing import Callable, Tuple, Union
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

import numpy as np

# from netket.vqs import MCMixedState
from .state import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree, Array

from .state import entropy_grad

@entropy_grad.dispatch
def entropy_grad_nochunking(
    vstate: MCMixedState, 
    chunk_size: None,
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

    grads, new_model_state = _entropy_grad_nochunking(
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        σσp,
    )

    if mutable is not False:
        vstate.model_state = new_model_state

    return grads


@partial(jax.jit, static_argnums=(0, 1, 2))
def _entropy_grad_nochunking(
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    σσp: jnp.ndarray,
) -> Tuple[PyTree, PyTree]:

    n_samples = σσp.shape[0] * mpi.n_nodes
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    is_mutable = mutable is not False
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]

    _, vjp_fun_diag, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun_diag(
            {"params": w, **model_state}, σ, mutable=mutable
        ),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]

    grads = tree_map(lambda x, y: 2 * (x - y), der_logs_ave, der_logs_diag_ave)

    grads = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        grads,
        parameters,
    )

    return jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
