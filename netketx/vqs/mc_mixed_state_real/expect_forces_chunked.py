from typing import Callable, Tuple
from functools import partial

import jax
from jax import numpy as jnp
from jax import tree_map

from flax.core.scope import CollectionFilter

from netket import jax as nkjax
from netketx import jax as nkjax_real

from netket.stats import Stats, statistics
from netket.utils import mpi
from netket.utils.types import PyTree
from netket.operator import DiscreteOperator

from .state import MCMixedStateReal
from .state import expect_and_forces_operator

from .kernels import local_value_op_op_cost, local_grad_value_op_op_cost
from .kernels import local_value_op_op_cost_chunked, local_grad_value_op_op_cost_chunked

# Register a new method for the expect_and_forces_operator function
@expect_and_forces_operator.dispatch
def expect_and_forces_operator_chunked(
    vstate: MCMixedStateReal,
    Ô: DiscreteOperator,
    chunk_size: int,
    *args,
    mutable: CollectionFilter,
    **kwargs,
) -> Tuple[Stats, PyTree]:
    # Extract samples and diagonal samples from the state
    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    # Reshape samples to 2D if they are not already
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    # Get the local arguments of σ
    args = Ô.get_conn_padded(σ)

    # Compute the expectation value and its gradient
    Ō, Ō_grad, new_model_state = _forces_expect_hermitian_chunked(
        local_value_op_op_cost,
        local_grad_value_op_op_cost,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        chunk_size,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )

    # Update the model state if it is mutable
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad

# Define a function to compute the expectation value and its gradient in chunks
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5))
def _forces_expect_hermitian_chunked(
    local_value_kernel: Callable,
    local_grad_value_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    chunk_size: int,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:
    # Define functions for the density matrix elements
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    rho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples to 2D if they are not already
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    # Compute the total number of samples
    n_samples_diag_per_rank = σ.shape[0]
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute the local values in chunks
    # O_loc = local_value_kernel_chunked(
    #     rho,
    #     parameters,
    #     σ,
    #     local_value_args,
    #     chunk_size=chunk_size,
    # )
    local_value_vmap = jax.vmap(
        partial(local_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    O_loc = local_value_vmap(parameters, σ, local_value_args)
    # Compute the statistics of the local values
    Ō = statistics(O_loc.reshape(σ.shape[:-1]).T)  # mpi_statistics?

    # Compute the gradient of the local values in chunks
    local_grad_values_vmap = nkjax.vmap_chunked(
        partial(local_grad_value_kernel, rho),
        in_axes=(None, 0, 0),
        chunk_size=chunk_size,
    )
    der_loc_vals = local_grad_values_vmap(parameters, σ, local_value_args)

    # Normalize the gradient values
    der_loc_vals = tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # # Compute the gradient of the diagonal of the density matrix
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
    #     new_model_state = None
    # else:
    #     raise NotImplementedError
    # # Compute the average gradient of the diagonal
    # der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag_per_rank) / n_samples_diag)[0]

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
