from functools import partial
from typing import Callable, Tuple

import jax
from jax import numpy as jnp
from flax.core.scope import CollectionFilter
from netket.stats import Stats, statistics
from netket.utils import mpi
from netket.utils.types import PyTree

from netket import jax as nkjax

from netket.operator import DiscreteOperator

from .state import MCMixedState
from .state import expect_and_forces_operator

from .kernels import local_values_op_op_cost_chunked


# Dispatch function for the expect_and_forces_operator
@expect_and_forces_operator.dispatch
def expect_and_forces_operator_chunked(
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    chunk_size: int,
    *args,
    mutable: CollectionFilter,
    **kwargs,
) -> Tuple[Stats, PyTree]:
    # Get samples from the state
    σ = vstate.diagonal.samples

    # Reshape samples if they are not 2-dimensional
    σ = σ.reshape((-1, σ.shape[-1])) if jnp.ndim(σ) != 2 else σ

    # Get local arguments of σ
    args = Ô.get_conn_padded(σ)

    # Calculate expectation value and gradient
    Ō, Ō_grad, new_model_state = _forces_expect_hermitian_chunked(
        local_values_op_op_cost_chunked,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        chunk_size,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )

    # Update model state if mutable is not False
    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad


# Function to calculate expectation value and gradient for chunked dataset
@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def _forces_expect_hermitian_chunked(
    local_values_kernel_chunked: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    chunk_size: int,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:
    # Define log-density functions
    logrho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    logrho_diag = lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape samples to 2D if not already
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    σp, mel = local_value_args

    n_samples_per_rank = σ.shape[0]
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    # Calculate local values for chunked dataset
    O_locs = local_values_kernel_chunked(
        model_apply_fun,
        {"params": parameters, **model_state},
        σ,
        local_value_args,
        chunk_size=chunk_size,
    )

    # Calculate expectation value
    O_loc = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_loc.reshape((n_chains, -1)))
    O_locs = O_locs.reshape(-1)

    # Compute vjp of logrho
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))

    if mutable is False:
        # Compute vjp for chunked dataset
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
        new_model_state = None
    else:
        raise NotImplementedError

    # Calculate gradient of expectation value
    der_loc_vals = vjp_fun_chunked(O_locs / n_samples_diag)[0]
    der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_per_rank) / n_samples_diag)[0]

    Ō_grad = jax.tree_map(lambda x, y: x - Ō.mean * y, der_loc_vals, der_logs_diag_ave)

    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad), new_model_state
