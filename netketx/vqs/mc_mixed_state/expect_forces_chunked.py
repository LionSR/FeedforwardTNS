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

from .kernels import local_values_op_op_cost
from .kernels import local_values_op_op_cost_chunked


# fallback to the non-chunked version
# @expect_and_forces_operator.dispatch
# def expect_and_forces_operator_nochunking(
#     vstate: MCMixedState,
#     operator: DiscreteOperator,
#     chunk_size: int,
#     *args,
#     **kwargs,
# ):
#     return expect_and_forces_operator(vstate, operator, None, *args, **kwargs)

# fallback to the non-chunked version
@expect_and_forces_operator.dispatch
def expect_and_forces_operator_chunked(
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    chunk_size: int,
    *args,
    mutable: CollectionFilter,
    **kwargs,
) -> Tuple[Stats, PyTree]:
    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    print("σ_shape is=", σ.shape, "chunk_size=", chunk_size)

    args = Ô.get_conn_padded(σ)
    
    Ō, Ō_grad, new_model_state = _forces_expect_hermitian_chunked(
        local_values_op_op_cost,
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

    logpsi = lambda w, σ: model_apply_fun(
        {"params": w, **model_state}, σ, mutable=mutable
    )

    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    σp, mel = local_value_args

    n_samples_diag = σ.shape[0] * mpi.n_nodes

    local_values_vmap = jax.vmap(
        partial(local_values_kernel_chunked, logpsi),
        in_axes=(None, 0, 0),
        out_axes=0,
    )
    
    O_locs = local_values_vmap(parameters, σ, local_value_args)
    O_loc = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_loc.reshape(σ_shape[:-1]).T) # mpi_statistics?

    # The first part of the energy gradient: compute the vjp of logpsi
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(
        σp, σ
    )
    O_locs = O_locs.reshape(-1)  # added
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))  # added

    # Then compute the vjp.
    # Code is a bit more complex than a standard one because we support
    # mutable state (if it's there)
    is_mutable = mutable is not False
    if mutable is False:
        vjp_fun_chunked = nkjax.vjp_chunked(
            lambda w, σ_σp: model_apply_fun({"params": w, **model_state}, σ_σp),
            parameters,
            σ_σp,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )

        vjp_fun_diag_chunked = nkjax.vjp_chunked(
            lambda w, σ: model_apply_fun_diag({"params": w, **model_state}, σ),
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
    
    der_loc_vals = vjp_fun_chunked(O_locs / n_samples_diag)[0]

    # The second part of the energy gradient: compute the vjp of logpsi_diag
    # der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones_like(_).real / n_samples_diag)[0]
    der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag).real / n_samples_diag)[0]

    Ō_grad = jax.tree_map(lambda x, y: x - Ō.mean * y, der_loc_vals, der_logs_diag_ave)

    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad), new_model_state

