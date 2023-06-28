from typing import Callable, Tuple, Union
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

from .state import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree

from .kernels import local_values_op_op_cost
from .kernels import local_value_and_grad_op_op_cost

from .state import free_energy_and_grad


# Dispatch function for free energy and gradient calculation without chunking
@free_energy_and_grad.dispatch
def free_energy_and_grad_nochunking(
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    beta: Union[float, int],
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    # Extract samples from the state
    σσp = vstate.samples
    σ = vstate.diagonal.samples

    # Reshape samples to 2D if they are not
    # σσp_shape = σσp.shape
    # if jnp.ndim(σσp) != 2:
    #     σσp = σσp.reshape((-1, σσp_shape[-1]))
    # n_chains = σ.shape[0]
    # if σ.ndim >= 3:
    #     σ = jax.lax.collapse(σ, 0, 2)

    args = Ô.get_conn_padded(σ)

    # Compute the free energy, gradients and new model state
    Ō, grads, new_model_state = _free_energy_and_grad_nochunking(
        beta,
        local_value_and_grad_op_op_cost,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σσp,
        σ,
        args,
    )

    # Update the model state if mutable is not False
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, grads


# JIT compiled function for free energy and gradient calculation without chunking
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def _free_energy_and_grad_nochunking(
    beta: Union[float, int],
    local_value_and_grad_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σσp: jnp.ndarray,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:
    # Define logrho function
    logrho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    logrho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)
    if σσp.ndim >= 3:
        σσp = jax.lax.collapse(σσp, 0, 2)

    # Compute number of samples
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = n_samples_per_rank * mpi.n_nodes
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute the vjp of logrho_diag
    is_mutable = mutable is not False
    log_ρσ_σ, vjp_fun_diag, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.full(n_samples_diag_per_rank, 1.0 / n_samples_diag))[0]

    # σp, mel = local_value_args

    # Define a function to compute local values using vmap
    # local_values_vmap = jax.vmap(
    #     partial(local_values_kernel, logrho),
    #     in_axes=(None, 0, 0),
    #     out_axes=0,
    # )

    # Compute the local values of the operator
    # O_locs = local_values_vmap(parameters, σ, local_value_args)
    # O_loc = jnp.sum(O_locs, axis=1)

    O_loc, der_loc_vals = local_value_and_grad_kernel(logrho, parameters, σ, log_ρσ_σ, local_value_args)
    Ō = statistics(O_loc.reshape((n_chains, -1)))
    der_loc_vals = jax.tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # Compute the vjp of logrho
    # σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)
    # O_locs = O_locs.reshape(-1)
    # σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))

    # Compute the vjp with support for mutable state
    # _, vjp_fun, *new_model_state = nkjax.vjp(
    #     lambda w: model_apply_fun({"params": w, **model_state}, σ_σp, mutable=mutable),
    #     parameters,
    #     conjugate=True,
    #     has_aux=is_mutable,
    # )
    # new_model_state = new_model_state[0] if is_mutable else None
    # der_loc_vals = vjp_fun(O_locs / n_samples_diag)[0]

    # Compute the first part of the entropy gradient
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    # der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]
    der_logs_ave = vjp_fun(jnp.full(n_samples_per_rank, 1.0 / n_samples))[0]

    # Combine the energy and entropy gradients
    grads = jax.tree_map(
        lambda x, y, z: beta * (x - Ō.mean * y) + 2 * (z - y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    # Adjust the gradients to match the data type of the parameters
    grads = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    # Return the free energy, gradients and new model state
    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
