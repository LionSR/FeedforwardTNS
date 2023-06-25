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
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    args = Ô.get_conn_padded(σ)

    # Compute the free energy, gradients and new model state
    Ō, grads, new_model_state = _free_energy_and_grad_nochunking(
        beta,
        local_values_op_op_cost,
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
    local_values_kernel: Callable,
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

    # Reshape σ to 2D if it is not
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    # Compute the number of samples
    n_samples = σσp.shape[0] * mpi.n_nodes
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    σp, mel = local_value_args

    # Define a function to compute local values using vmap
    local_values_vmap = jax.vmap(
        partial(local_values_kernel, logrho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )

    # Compute the local values of the operator
    O_locs = local_values_vmap(parameters, σ, local_value_args)
    O_loc = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_loc.reshape(σ_shape[:-1]).T)

    # Compute the vjp of logrho
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)
    O_locs = O_locs.reshape(-1)
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))

    # Compute the vjp with support for mutable state
    is_mutable = mutable is not False
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σ_σp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_loc_vals = vjp_fun(O_locs / n_samples_diag)[0]

    # Compute the vjp of logrho_diag
    _, vjp_fun_diag, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]

    # Compute the first part of the entropy gradient
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]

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
