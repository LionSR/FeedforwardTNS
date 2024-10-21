from functools import partial
from collections.abc import Callable

import jax
from jax import numpy as jnp
from flax.core.scope import CollectionFilter, DenyList  # noqa: F401

from netket import jax as nkjax
from netket.stats import Stats, statistics
from netket.utils import mpi
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from netket.operator import (
    DiscreteOperator,
)

from netket.vqs import MCMixedState

# from .kernels import local_values_op_op_cost
from .kernels import local_value_and_grad_op_op_cost_batch

from .state import expect_and_forces_operator


@expect_and_forces_operator.dispatch
def expect_and_forces_operator_nochunking(  # noqa: F811
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> tuple[Stats, PyTree]:
    # Extract samples from the state
    σ = vstate.diagonal.samples

    args = Ô.get_conn_padded(σ)

    # Compute expectation values and gradients
    Ō, Ō_grad, new_model_state = _forces_expect_hermitian_nochunking(
        local_value_and_grad_op_op_cost_batch,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )

    # Update model state if mutable
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _forces_expect_hermitian_nochunking(
    local_value_and_grad_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> tuple[PyTree, PyTree]:
    # Define log-density functions
    logrho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    # logrho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples to 2D if they are not
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    n_samples_diag_per_rank = σ.shape[0]
    n_samples_diag = n_samples_diag_per_rank * mpi.n_nodes

    # Compute the vjp of logrho_diag
    is_mutable = mutable is not False
    log_ρσ_σ, vjp_fun_diag, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.full(n_samples_diag_per_rank, 1.0 / n_samples_diag))[0]

    # compute the local value and gradient
    O_loc, der_loc_vals = local_value_and_grad_kernel(logrho, parameters, σ, log_ρσ_σ, local_value_args)
    Ō = statistics(O_loc.reshape((n_chains, -1)))
    der_loc_vals = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0) / n_samples_diag, der_loc_vals)

    # Compute gradient of the expectation value
    Ō_grad = jax.tree_util.tree_map(lambda x, y: x - Ō.mean * y, der_loc_vals, der_logs_diag_ave)

    return Ō, jax.tree_util.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad), new_model_state
