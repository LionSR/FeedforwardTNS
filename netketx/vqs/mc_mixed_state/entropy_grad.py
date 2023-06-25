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


@entropy_grad.dispatch
def entropy_grad_nochunking(
    vstate: MCMixedState,
    chunk_size: None,
    *,
    mutable: CollectionFilter = False,
) -> PyTree:
    # Get samples and diagonal samples
    σσp = vstate.samples
    σ = vstate.diagonal.samples

    # Compute the gradient and the new model state
    grads, new_model_state = _entropy_grad_nochunking(
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        σσp,
    )

    # Update the model state if mutable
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
    # Reshape samples to 2D if necessary
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ.shape[-1]))
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp.shape[-1]))

    # Compute the total number of samples
    n_samples = σσp.shape[0] * mpi.n_nodes
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    # Check if mutable
    is_mutable = mutable is not False

    # Compute the average derivative of the log likelihood
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]

    _, vjp_fun_diag, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]

    # Compute the gradient
    grads = tree_map(lambda x, y: 2 * (x - y), der_logs_ave, der_logs_diag_ave)

    # Adjust the gradient for complex parameters
    grads = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    # Sum the gradients across all MPI processes
    return jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
