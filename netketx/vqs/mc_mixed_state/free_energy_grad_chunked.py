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

from .kernels import local_values_op_op_cost_chunked

from .state import free_energy_and_grad


# Dispatch function for free energy and gradient calculation with chunked data
@free_energy_and_grad.dispatch
def free_energy_and_grad_chunked(
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    beta: Union[float, int],
    chunk_size: int,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    # Prepare the samples
    σσp = vstate.samples
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))

    σ = vstate.diagonal.samples
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    # Get the connection arguments
    args = Ô.get_conn_padded(σ)

    # Calculate the free energy and gradient
    Ō, grads, new_model_state = _free_energy_and_grad_chunked(
        beta,
        local_values_op_op_cost_chunked,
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
    beta: Union[float, int],
    local_values_kernel_chunked: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    chunk_size: int,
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

    # Prepare the samples
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))

    # Calculate the number of samples
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = n_samples_per_rank * mpi.n_nodes
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Get the local values
    σp, mel = local_value_args

    # Calculate the local values with the kernel
    O_locs = local_values_kernel_chunked(
        logrho,
        parameters,
        σ,
        local_value_args,
        chunk_size=chunk_size,
    )

    # Calculate the local energy and reshape the local values
    O_loc = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_loc.reshape((n_chains, -1)))
    O_locs = O_locs.reshape(-1)

    # Prepare the samples for the vjp calculation
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))

    # Compute the vjp
    if mutable is False:
        # Define the vjp functions for chunked data
        vjp_fun_chunked = nkjax.vjp_chunked(
            logrho,
            parameters,
            σ_σp,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )

        vjp_fun_diag_chunked = nkjax.vjp_chunked(
            logrho_diag,
            parameters,
            σ,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )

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
    der_loc_vals = vjp_fun_chunked(O_locs / n_samples_diag)[0]
    der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag_per_rank) / n_samples_diag)[0]
    der_logs_ave = vjp_fun_chunked_σσp(jnp.ones(n_samples_per_rank) / n_samples)[0]

    # Combine the gradients
    grads = tree_map(
        lambda x, y, z: beta * (x - Ō.mean * y) + 2 * (z - y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    # Adjust the gradients to match the parameter types
    grads = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    # Return the local energy, the gradients and the new model state
    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
