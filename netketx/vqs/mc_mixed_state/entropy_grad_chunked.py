from typing import Callable, Tuple
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree, Array

from .state import MCMixedState
from .state import entropy_grad


# Dispatch function for entropy gradient calculation with chunking
@entropy_grad.dispatch
def entropy_grad_chunked(
    vstate: MCMixedState,
    chunk_size: int,
    *,
    mutable: CollectionFilter = False,
) -> PyTree:
    # Extract samples
    σσp = vstate.samples
    σ = vstate.diagonal.samples

    # Reshape if necessary
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    # Compute entropy gradient and new model state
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

    # Update model state if mutable
    if mutable is not False:
        vstate.model_state = new_model_state

    return grads


# JIT compiled function for chunked entropy gradient calculation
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
    # Compute number of samples per rank and total
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = n_samples_per_rank * mpi.n_nodes
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # If mutable is False, compute chunked VJP functions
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

    # Compute average derivative of log rhos
    der_logs_ave = vjp_fun_chunked(jnp.ones(n_samples_per_rank) / n_samples)[0]
    der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag_per_rank).real / n_samples_diag)[0]

    # Compute gradients
    grads = tree_map(lambda x, y: 2 * (x - y), der_logs_ave, der_logs_diag_ave)

    # Adjust gradients for complex parameters
    grads = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    # Return gradients and new model state
    return jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
