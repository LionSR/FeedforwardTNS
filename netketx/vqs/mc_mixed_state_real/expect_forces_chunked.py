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
# from .kernels import local_values_op_op_cost_chunked, local_grad_value_op_op_cost_chunked


@expect_and_forces_operator.dispatch
def expect_and_forces_operator_chunked(
    vstate: MCMixedStateReal,
    Ô: DiscreteOperator,
    chunk_size: int,
    *args,
    mutable: CollectionFilter,
    **kwargs,
) -> Tuple[Stats, PyTree]:
    # Get samples and args
    σ = vstate.diagonal.samples
    args = Ô.get_conn_padded(σ)

    Ō, Ō_grad, new_model_state = _forces_expect_hermitian_chunked(
        local_value_op_op_cost_chunked,
        local_grad_value_op_op_cost_chunked,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        chunk_size,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )

    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def _forces_expect_hermitian_chunked(
    local_value_kernel: Callable,
    local_grad_values_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    chunk_size: int,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:
    # Define rho and rho_diag functions
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    rho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples if necessary
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    σp, _ = local_value_args

    n_samples_diag_per_rank = σ.shape[0]
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute the local values

    O_locs = local_value_kernel_chunked(
        model_apply_fun,
        {"params": parameters, **model_state},
        σ,
        local_value_args,
        chunk_size=chunk_size,
    )

    O_loc = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_loc.reshape(σ_shape[:-1]).T)  # mpi_statistics?
    O_locs = O_locs.reshape(-1)  # added

    # The first part of the energy gradient: compute the vjp of rho
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))  # added

    if mutable is False:
        vjp_fun_vals_chunked = nkjax_real.vjp_chunked(
            rho,
            parameters,
            σ_σp,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )

        vjp_fun_diag_chunked = nkjax_real.vjp_chunked(
            rho_diag,
            parameters,
            σ,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )
        new_model_state = None
    else:
        raise NotImplementedError

    der_loc_vals = vjp_fun_vals_chunked(O_locs / n_samples_diag)[0]
    der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag_per_rank) / n_samples_diag)[0]

    # Compute the final gradient of the operator
    Ō_grad = tree_map(lambda x, y: x - Ō.mean * y, der_loc_vals, der_logs_diag_ave)

    # Adjust gradients for real and complex parameters
    grads = tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grads,
        parameters,
    )

    return Ō, tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad), new_model_state
