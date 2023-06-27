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
from .kernels import local_value_and_grad_op_op_cost
from .kernels import local_value_and_grad_op_op_cost2
from .kernels import local_value_and_grad_op_op_cost2_batch


# Dispatch function for calculating finite energy and gradient without chunking
@finite_energy_and_grad.dispatch
def finite_energy_and_grad_nochunking(
    vstate: MCMixedStateReal,
    Ô: DiscreteOperator,
    Etarget: Union[float, int],
    lamda: Union[float, int],
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    # Extract samples and diagonal samples from the mixed state
    σ = vstate.diagonal.samples
    σσp = vstate.samples
    
    # Reshape samples if they are not 2-dimensional
    # σ = σ.reshape((-1, σ.shape[-1])) if jnp.ndim(σ) != 2 else σ
    # σσp = σσp.reshape((-1, σσp.shape[-1])) if jnp.ndim(σσp) != 2 else σσp
    
    # Get local arguments of σ using the discrete operator
    args = Ô.get_conn_padded(σ)

    # Calculate the finite energy and gradient without chunking
    Ō, grads, new_model_state = _finite_energy_and_grad_nochunking(
        Etarget,
        lamda,
        local_value_and_grad_op_op_cost2_batch,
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


# This function calculates the finite energy and gradient without chunking
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5))
def _finite_energy_and_grad_nochunking(
    Etarget: Union[float, int],
    lamda: Union[float, int],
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
    # Define a function rho that applies the model to the parameters and samples
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples and diagonal samples if they are not 2-dimensional
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)
    if σσp.ndim >= 3:
        σσp = jax.lax.collapse(σσp, 0, 2)

    # Calculate the number of samples per rank and the total number of samples
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = n_samples_per_rank * mpi.n_nodes
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute the vjp of rho_diag
    is_mutable = mutable is not False
    ρσ_σ, vjp_fun_diag, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    # Compute average of vjp_fun_diag
    der_logs_diag_ave = vjp_fun_diag(jnp.full(n_samples_diag_per_rank, 1.0 / n_samples_diag))[0]

    # Compute local values of the operator using the local value kernel and the rho function
    # local_value_and_grad_vmap = jax.vmap(
    #     partial(local_value_and_grad_kernel, rho),
    #     in_axes=(None, 0, 0, 0),
    #     out_axes=0,
    # )
    # O_loc, der_loc_vals = local_value_and_grad_vmap(parameters, σ, ρσ_σ, local_value_args)

    O_loc, der_loc_vals = local_value_and_grad_kernel(
        rho, 
        parameters, 
        σ,
        ρσ_σ, 
        local_value_args
    )

    Ō = statistics(O_loc.reshape((n_chains, -1)))
    der_loc_vals = jax.tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # Compute the first part of the entropy gradient
    _, vjp_fun, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_ave = vjp_fun(jnp.full(n_samples_per_rank, 1.0 / n_samples))[0]

    # Combine two parts of the gradients (energy, entropy) together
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

    # Return the operator statistics, the gradient, and the new model state
    return Ō, tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state
