from typing import Callable, Tuple
from functools import partial

import jax
import jax.numpy as jnp
from jax import tree_map

from flax.core.scope import CollectionFilter

from netket import jax as nkjax
from netketx import jax as nkjax_real

from netket.utils import mpi
from netket.utils.types import PyTree, Array
from netket.stats import Stats, statistics, mean

from .state import MCMixedStateReal
from .state import entropy_grad


@entropy_grad.dispatch
def entropy_grad_chunked(
    vstate: MCMixedStateReal,
    chunk_size: int,
    *,
    mutable: CollectionFilter = False,
) -> PyTree:
    # Get samples and diagonal samples
    σ = vstate.diagonal.samples
    σσp = vstate.samples

    # Calculate gradients and new model state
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


# JIT compiled function for entropy gradient calculation with chunking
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
    # Define rho=<s|rho|s'> and rho_diag=<s|rho|s> functionss
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    rho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples if necessary
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)
    if σσp.ndim >= 3:
        σσp = jax.lax.collapse(σσp, 0, 2)

    # Calculate number of samples
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = n_samples_per_rank * mpi.n_nodes
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # # Compute the vjp of rho and rho_diag
    # if mutable is False:
    #     # Calculate gradients for σσp
    #     vjp_fun_chunked = nkjax_real.vjp_chunked(
    #         rho,
    #         parameters,
    #         σσp,
    #         conjugate=True,
    #         chunk_size=chunk_size,
    #         chunk_argnums=1,
    #         nondiff_argnums=1,
    #     )

    #     # Calculate gradients for σ
    #     vjp_fun_diag_chunked = nkjax_real.vjp_chunked(
    #         rho_diag,
    #         parameters,
    #         σ,
    #         conjugate=True,
    #         chunk_size=chunk_size,
    #         chunk_argnums=1,
    #         nondiff_argnums=1,
    #     )

    #     new_model_state = None
    # else:
    #     raise NotImplementedError

    # der_logs_ave = vjp_fun_chunked(jnp.ones(n_samples_per_rank) / n_samples)[0]
    # der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag_per_rank) / n_samples_diag)[0]

    # Compute the vjp of rho_diag
    is_mutable = mutable is not False
    _, vjp_fun_diag, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None

    # Compute average of vjp_fun_diag
    der_logs_diag_ave = vjp_fun_diag(jnp.full(n_samples_diag_per_rank, 1.0 / n_samples_diag))[0]

    # Compute the vjp of rho
    _, vjp_fun, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    # Compute average of vjp_fun
    der_logs_ave = vjp_fun(jnp.full(n_samples_per_rank, 1.0 / n_samples))[0]

    # Calculate final gradients
    grads = tree_map(lambda x, y: 2 * (x - y), der_logs_ave, der_logs_diag_ave)

    # Adjust gradients for complex parameters
    grads = tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    # Return gradients and new model state
    return tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
