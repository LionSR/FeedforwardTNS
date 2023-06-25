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

# Dispatch function for calculating finite energy and gradient without chunking
# This function takes in a mixed state, a discrete operator, a target energy, a lambda value, and a chunk size
# It returns a tuple containing the statistics of the operator and the gradient of the PyTree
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
    # Reshape samples and diagonal samples if they are not 2-dimensional
    σ = σ.reshape((-1, σ.shape[-1])) if jnp.ndim(σ) != 2 else σ
    σσp = σσp.reshape((-1, σσp.shape[-1])) if jnp.ndim(σσp) != 2 else σσp
    # Get local arguments of σ using the discrete operator
    args = Ô.get_conn_padded(σ)

    # Calculate the finite energy and gradient without chunking
    Ō, grads, new_model_state = _finite_energy_and_grad_nochunking(
        Etarget,
        lamda,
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

    # Update the model state if mutable is not False
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, grads

# This function calculates the finite energy and gradient without chunking
# It takes in a target energy, a lambda value, two kernel functions, two model apply functions, a mutable filter, parameters, model state, two sample arrays, and local value arguments
# It returns a tuple containing the PyTree of the operator, the gradient of the PyTree, and the new model state
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6))
def _finite_energy_and_grad_nochunking(
    Etarget: Union[float, int],
    lamda: Union[float, int],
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
    # Define a function rho that applies the model to the parameters and samples
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples and diagonal samples if they are not 2-dimensional
    σ = σ.reshape((-1, σ.shape[-1])) if jnp.ndim(σ) != 2 else σ
    σσp = σσp.reshape((-1, σσp.shape[-1])) if jnp.ndim(σσp) != 2 else σσp

    # Calculate the number of samples per rank and the total number of samples
    n_samples_per_rank = σσp.shape[0]
    n_samples_diag_per_rank = σ.shape[0]
    n_samples = n_samples_per_rank * mpi.n_nodes
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute local values of the operator using the local value kernel and the rho function
    local_value_vmap = jax.vmap(
        partial(local_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    O_loc = local_value_vmap(parameters, σ, local_value_args)
    Ō = statistics(O_loc.reshape(σ.shape[:-1]).T)

    # Compute the vjp of rho for the first part of the energy gradient using the local grad value kernel and the rho function
    local_grad_values_vmap = jax.vmap(
        partial(local_grad_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    der_loc_vals = local_grad_values_vmap(parameters, σ, local_value_args)
    der_loc_vals = jax.tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # Compute the vjp of rho_diag for the second part of the energy gradient
    is_mutable = mutable is not False
    _, vjp_fun_diag, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.full(n_samples_diag_per_rank, 1.0 / n_samples_diag))[0]

    # Compute the first part of the entropy gradient
    _, vjp_fun, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_ave = vjp_fun(jnp.full(n_samples_per_rank, 1.0 / n_samples))[0]

    # Add the two parts of the gradients (energy, entropy) together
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
