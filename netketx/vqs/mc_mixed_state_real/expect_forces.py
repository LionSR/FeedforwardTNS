from functools import partial
from typing import Callable, Tuple

import jax
from jax import numpy as jnp
from flax.core.scope import CollectionFilter

from netket import jax as nkjax
from netket.stats import Stats, statistics
from netket.utils import mpi
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from netket.operator import (
    DiscreteOperator,
)

# from netket.vqs import MCMixedState
from .state import MCMixedStateReal

from .kernels import local_values_op_op_cost
from .kernels import local_value_op_op_cost

# from netketx.vqs.mc_state_real import local_value_op_op_cost
from .kernels import local_grad_value_op_op_cost


from .state import expect_and_forces_operator
from netketx import jax as nkjax_real


@expect_and_forces_operator.dispatch
def expect_and_forces_operator_nochunking(  # noqa: F811
    vstate: MCMixedStateReal,
    Ô: DiscreteOperator,
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    # print("σ_shape is=", σ.shape)

    args = Ô.get_conn_padded(σ)

    Ō, Ō_grad, new_model_state = _forces_expect_hermitian_nochunking(
        # local_values_op_op_cost,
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

    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def _forces_expect_hermitian_nochunking(
    local_value_kernel: Callable,
    local_grad_values_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:
    rho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)

    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    n_samples_diag_per_rank = σ.shape[0]
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    local_value_vmap = jax.vmap(
        partial(local_value_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )

    O_loc = local_value_vmap(parameters, σ, local_value_args)
    Ō = statistics(O_loc.reshape(σ_shape[:-1]).T)  # mpi_statistics?
    # The first part of the energy gradient: compute the vjp of rho

    # Then compute the vjp.

    local_grad_values_vmap = jax.vmap(
        partial(local_grad_values_kernel, rho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    der_loc_vals = local_grad_values_vmap(parameters, σ, local_value_args)
    der_loc_vals = jax.tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # The second part of the energy gradient: compute the vjp of rho_diag
    is_mutable = mutable is not False
    _, vjp_fun_diag, *new_model_state = nkjax_real.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_) / n_samples_diag)[0]

    Ō_grad = jax.tree_map(lambda x, y: x - Ō.mean * y, der_loc_vals, der_logs_diag_ave)

    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad), new_model_state
