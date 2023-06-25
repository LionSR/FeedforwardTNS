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
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree

from .kernels import local_value_op_op_cost, local_grad_value_op_op_cost

from .state import MCMixedStateReal
from .state import free_energy_and_grad


# Dispatch function for calculating free energy and gradient without chunking
# This function takes in a mixed state, an operator, a beta value, and a chunk size
# It returns a tuple of statistics and a PyTree
@free_energy_and_grad.dispatch
def free_energy_and_grad_nochunking(
    vstate: MCMixedStateReal,
    Ô: DiscreteOperator,
    beta: Union[float, int],
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    # Extract samples and diagonal samples from the mixed state
    σ = vstate.diagonal.samples
    σσp = vstate.samples
    # Reshape samples if they are not 2-dimensional
    σ = σ.reshape((-1, σ.shape[-1])) if jnp.ndim(σ) != 2 else σ
    σσp = σσp.reshape((-1, σσp.shape[-1])) if jnp.ndim(σσp) != 2 else σσp
    # Get local arguments of σ
    args = Ô.get_conn_padded(σ)

    # Compute free energy and gradient
    Ō, grads, new_model_state = _free_energy_and_grad_nochunking(
        beta,
        local_value_op_op_cost,
        local_grad_value_op_op_cost,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σσp,
        σ,
        args,
    )

    # Update model state if mutable is not False
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, grads


# Function to compute free energy and gradient without chunking
# This function takes in a beta value, two kernel functions, two model apply functions, a mutable filter,
# a PyTree of parameters and model state, two arrays of samples, and a PyTree of local value arguments
# It returns a tuple of PyTree
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5))
def _free_energy_and_grad_nochunking(
    beta: Union[float, int],
    local_value_kernel: Callable,
    local_grad_value_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σσp: jnp.ndarray,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:
    # Define functions for rho and rho_diag
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    rho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples if they are not 2-dimensional
    σ = σ.reshape((-1, σ.shape[-1])) if jnp.ndim(σ) != 2 else σ
    σσp = σσp.reshape((-1, σσp.shape[-1])) if jnp.ndim(σσp) != 2 else σσp

    # Compute number of samples
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = n_samples_per_rank * mpi.n_nodes
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute local values of the operator
    local_value_vmap = jax.vmap(
        partial(local_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    O_loc = local_value_vmap(parameters, σ, local_value_args)
    Ō = statistics(O_loc.reshape(σ.shape[:-1]).T)

    # Compute the vjp with O_loc
    local_grad_values_vmap = jax.vmap(
        partial(local_grad_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    der_loc_vals = local_grad_values_vmap(parameters, σ, local_value_args)
    der_loc_vals = jax.tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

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

    # Compute gradients
    grads = tree_map(
        lambda x, y, z: beta * (x - Ō.mean * y) + 2 * (z - y),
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
