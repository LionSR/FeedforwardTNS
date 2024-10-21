from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter, DenyList  # noqa: F401

from .state import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics
from netket.utils.types import PyTree

from .kernels import local_value_and_grad_op_op_cost

from .state import free_energy_and_grad


# Dispatch function for free energy and gradient calculation with chunked data
@free_energy_and_grad.dispatch
def free_energy_and_grad_chunked(
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    beta: float | int,
    chunk_size: int,
    *,
    mutable: CollectionFilter,
) -> tuple[Stats, PyTree]:
    # Get samples
    σ = vstate.diagonal.samples
    σσp = vstate.samples

    # Reshape samples if necessary
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp.shape[-1]))

    # Get the connection arguments
    args = Ô.get_conn_padded(σ)

    # Calculate the free energy and gradient
    Ō, grads, new_model_state = _free_energy_and_grad_chunked(
        beta,
        local_value_and_grad_op_op_cost,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        chunk_size,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σσp,
        σ,
        args,
    )

    # Update the model state if mutable
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, grads


# JIT compiled function for free energy and gradient calculation with chunked data
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5))
def _free_energy_and_grad_chunked(
    beta: float | int,
    local_value_and_grad_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    chunk_size: int,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σσp: jnp.ndarray,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> tuple[PyTree, PyTree]:
    # Define logrho function
    logrho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    # logrho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Get samples
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)
    if σσp.ndim >= 3:
        σσp = jax.lax.collapse(σσp, 0, 2)

    # Calculate the number of samples
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = n_samples_per_rank * mpi.n_nodes
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute the vjp of rho_diag
    is_mutable = mutable is not False
    log_ρσ_σ, vjp_fun_diag, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    # Compute average of vjp_fun_diag
    der_logs_diag_ave = vjp_fun_diag(jnp.full(n_samples_diag_per_rank, 1.0 / n_samples_diag))[0]

    # Compute local values and gradients of the operator
    local_value_and_grad_vmap = nkjax.vmap_chunked(
        partial(local_value_and_grad_kernel, logrho),
        in_axes=(None, 0, 0, 0),
        chunk_size=chunk_size,
    )
    O_loc, der_loc_vals = local_value_and_grad_vmap(parameters, σ, log_ρσ_σ, local_value_args)

    # Compute the statistics of the local values
    Ō = statistics(O_loc.reshape((n_chains, -1)))
    # Normalize gradient values
    der_loc_vals = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # Compute the vjp
    if mutable is False:
        # Define the vjp functions for chunked data
        vjp_fun_chunked_σσp = nkjax.vjp_chunked(
            logrho,
            parameters,
            σσp,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )
        new_model_state = None
    else:
        raise NotImplementedError

    # Calculate the gradients
    der_logs_ave = vjp_fun_chunked_σσp(jnp.ones(n_samples_per_rank) / n_samples)[0]

    # Combine the gradients
    grads = jax.tree_util.tree_map(
        lambda x, y, z: beta * (x - Ō.mean * y) + 2 * (z - y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    # Adjust the gradients to match the parameter types
    grads = jax.tree_util.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    # Return the local energy, the gradients and the new model state
    return Ō, jax.tree_util.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
