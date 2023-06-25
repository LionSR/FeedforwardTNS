from typing import Callable, Tuple
from functools import partial

import jax
from jax import numpy as jnp
from jax import tree_map

from flax.core.scope import CollectionFilter

from netket import jax as nkjax
from netketx import jax as nkjax_real

from netket.utils import mpi
from netket.utils.types import PyTree
from netket.stats import Stats, statistics
from netket.operator import DiscreteOperator

from .state import MCMixedStateReal
from .state import expect_and_forces_operator

from .kernels import local_value_op_op_cost, local_grad_value_op_op_cost

# Register a new method for the expect_and_forces_operator function
@expect_and_forces_operator.dispatch
def expect_and_forces_operator_nochunking(
    vstate: MCMixedStateReal,
    Ô: DiscreteOperator,
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    # Extract samples and diagonal samples from the state
    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    # Reshape samples to 2D if they are not
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    # Get local arguments of σ
    args = Ô.get_conn_padded(σ)

    # Compute the expectation value and its gradient without chunking
    Ō, Ō_grad, new_model_state = _forces_expect_hermitian_nochunking(
        local_value_op_op_cost,
        local_grad_value_op_op_cost,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )

    # Update the model state if mutable is not False
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad

# Define a function to compute the expectation value and its gradient without chunking
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def _forces_expect_hermitian_nochunking(
    local_value_kernel: Callable,
    local_grad_value_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:
    # Define functions for rho=<s|rho|s'> and rho_diag=<s|rho|s>
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples to 2D if they are not
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    # Compute the total number of samples
    n_samples_diag_per_rank = σ.shape[0]
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute the local values using vmap
    local_value_vmap = jax.vmap(
        partial(local_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    O_loc = local_value_vmap(parameters, σ, local_value_args)
    # Compute the statistics of the local values
    Ō = statistics(O_loc.reshape(σ.shape[:-1]).T)  # mpi_statistics?

    # Compute the gradient of the local values using vmap
    local_grad_values_vmap = jax.vmap(
        partial(local_grad_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    der_loc_vals = local_grad_values_vmap(parameters, σ, local_value_args)
    der_loc_vals = tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # Compute the gradient of the diagonal of the density matrix
    is_mutable = mutable is not False
    _, vjp_fun_diag, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_) / n_samples_diag)[0]

    # Compute the final gradient of the operator
    Ō_grad = tree_map(lambda x, y: x - Ō.mean * y, der_loc_vals, der_logs_diag_ave)

    # Adjust gradients for real and complex parameters
    Ō_grad = tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        Ō_grad,
        parameters,
    )

    return Ō, tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad), new_model_state
