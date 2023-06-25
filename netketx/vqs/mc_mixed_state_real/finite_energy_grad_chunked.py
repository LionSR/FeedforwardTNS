from typing import Callable, Tuple, Union
from functools import partial

import jax
import jax.numpy as jnp
from jax import tree_map

from flax.core.scope import CollectionFilter

from netket import jax as nkjax
from netketx import jax as nkjax_real

from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket.utils.types import PyTree
from netket.stats import Stats, statistics, mean

from .state import MCMixedStateReal
from .state import finite_energy_and_grad

from .kernels import local_value_op_op_cost, local_grad_value_op_op_cost
from .kernels import local_value_op_op_cost_chunked, local_grad_value_op_op_cost_chunked

# Dispatch method for finite_energy_and_grad function
@finite_energy_and_grad.dispatch
def finite_energy_and_grad_chunked(
    vstate: MCMixedStateReal,
    Ô: DiscreteOperator,
    Etarget: Union[float, int],
    lamda: Union[float, int],
    chunk_size: int,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    # Extract samples and diagonal samples from the state
    σ = vstate.diagonal.samples
    σσp = vstate.samples
    # Reshape samples and diagonal samples if they are not 2D
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ.shape[-1]))
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp.shape[-1]))
    # Get local arguments of σ from the operator
    args = Ô.get_conn_padded(σ)

    # Compute the finite energy, gradients, and new model state
    Ō, grads, new_model_state = _finite_energy_and_grad_chunked(
        Etarget,
        lamda,
        local_value_op_op_cost,
        local_grad_value_op_op_cost,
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

    # Update the model state if mutable is not False
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, grads

# Function to compute the finite energy and gradients in chunks
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6, 7))
def _finite_energy_and_grad_chunked(
    Etarget: Union[float, int],
    lamda: Union[float, int],
    local_value_kernel: Callable,
    local_grad_value_kernel: Callable,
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
    # Define functions for rho=<s|rho|s'> and rho_diag=<s|rho|s>
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    rho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples and diagonal samples if they are not 2D
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))

    # Compute the number of samples per rank and total
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = σσp.shape[0] * mpi.n_nodes
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    # Compute the local values using the provided kernel
    # O_loc = local_value_kernel(
    #     rho,
    #     parameters,
    #     σ,
    #     local_value_args,
    #     chunk_size=chunk_size,
    # )

    # Compute local values of the operator
    local_value_vmap = jax.vmap(
        partial(local_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    O_loc = local_value_vmap(parameters, σ, local_value_args)

    Ō = statistics(O_loc.reshape(σ_shape[:-1]).T)

    # Compute the gradient of the local values
    local_grad_values_vmap = nkjax.vmap_chunked(
        partial(local_grad_value_kernel, rho),
        in_axes=(None, 0, 0),
        chunk_size=chunk_size,
    )
    der_loc_vals = local_grad_values_vmap(parameters, σ, local_value_args)
    # Normalize the local gradient values
    der_loc_vals = tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # # Compute the vjp of the density matrix
    # if mutable is False:
    #     vjp_fun_diag_chunked = nkjax_real.vjp_chunked(
    #         rho_diag,
    #         parameters,
    #         σ,
    #         conjugate=True,
    #         chunk_size=chunk_size,
    #         chunk_argnums=1,
    #         nondiff_argnums=1,
    #     )

    #     vjp_fun_chunked = nkjax_real.vjp_chunked(
    #         rho,
    #         parameters,
    #         σσp,
    #         conjugate=True,
    #         chunk_size=chunk_size,
    #         chunk_argnums=1,
    #         nondiff_argnums=1,
    #     )

    #     new_model_state = None
    # else:
    #     raise NotImplementedError

    # # Compute the average of the gradients
    # der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag_per_rank) / n_samples_diag)[0]
    # der_logs_ave = vjp_fun_chunked(jnp.ones(n_samples_per_rank) / n_samples)[0]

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

    # Combine the gradients from the energy and entropy parts
    grads = tree_map(
        lambda x, y, z: 2 * (z - y) + lamda**2 * (Ō.mean - Etarget) * (x - Ō.mean * y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    # Adjust gradients for real and complex parameters
    grads = tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    return Ō, tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
