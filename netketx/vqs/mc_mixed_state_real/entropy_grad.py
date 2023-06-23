from typing import Callable, Tuple
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

from netket.utils import mpi

from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree, Array

from .state import MCMixedStateReal
from .state import entropy_grad

from netket import jax as nkjax
from netketx import jax as nkjax_real

# Dispatch function for entropy gradient calculation without chunking
@entropy_grad.dispatch
def entropy_grad_nochunking(
    vstate: MCMixedStateReal,
    chunk_size: None,
    *,
    mutable: CollectionFilter = False,
) -> PyTree:
    # Get samples and reshape if necessary
    σσp = vstate.samples
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp.shape[-1]))

    # Get diagonal samples and reshape if necessary
    σ = vstate.diagonal.samples
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ.shape[-1]))

    # Calculate gradients and new model state
    grads, new_model_state = _entropy_grad_nochunking(
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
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

# JIT compiled function for entropy gradient calculation without chunking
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
    # Calculate number of samples
    n_samples = σσp.shape[0] * mpi.n_nodes
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    # Check if mutable
    is_mutable = mutable is not False

    # Calculate gradients and new model state for σσp
    _, vjp_fun, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]

    # Calculate gradients and new model state for σ
    _, vjp_fun_diag, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_) / n_samples_diag)[0]

    # Calculate final gradients
    grads = tree_map(lambda x, y: 2 * (x - y), der_logs_ave, der_logs_diag_ave)

    # Adjust gradients for complex parameters
    grads = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    # Return gradients and new model state
    return jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
