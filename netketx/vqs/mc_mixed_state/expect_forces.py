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

from netket.vqs import MCMixedState

from .kernels import local_values_op_op_cost

from .state import expect_and_forces_operator


@expect_and_forces_operator.dispatch
def expect_and_forces_operator_nochunking(  # noqa: F811
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    # Extract samples from the state
    σ = vstate.diagonal.samples
    # Reshape samples to 2D if they are not
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    args = Ô.get_conn_padded(σ)

    # Compute expectation values and gradients
    Ō, Ō_grad, new_model_state = _forces_expect_hermitian_nochunking(
        local_values_op_op_cost,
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
    local_values_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:
    # Define log-density functions
    logrho = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)
    
    # Reshape samples to 2D if they are not
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    
    σp, mel = local_value_args

    n_samples_diag = σ.shape[0] * mpi.n_nodes

    # Vectorize local values computation
    local_values_vmap = jax.vmap(
        partial(local_values_kernel, logrho),
        in_axes=(None, 0, 0),
        out_axes=0,
    )

    # Compute local values and their statistics
    O_locs = local_values_vmap(parameters, σ, local_value_args)
    O_loc = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_loc.reshape(σ_shape[:-1]).T)  # mpi_statistics?

    # Prepare for vjp computation
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)
    O_locs = O_locs.reshape(-1)  # added
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))  # added

    # Compute vjp for logrho
    is_mutable = mutable is not False
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σ_σp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_loc_vals = vjp_fun(O_locs / n_samples_diag)[0]

    # Compute vjp for logrho_diag
    _, vjp_fun_diag, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun_diag({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]

    # Compute gradient of the expectation value
    Ō_grad = jax.tree_map(lambda x, y: x - Ō.mean * y, der_loc_vals, der_logs_diag_ave)

    # Adjust gradient for complex parameters
    Ō_grad = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        Ō_grad,
        parameters,
    )

    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad), new_model_state
