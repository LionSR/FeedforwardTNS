from typing import Callable, Tuple, Union
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

from .state import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree

from .kernels import local_values_op_op_cost_chunked
# from .kernels import local_values_op_op_cost

from .state import free_energy_and_grad

# fallback to the non-chunked version
# @free_energy_and_grad.dispatch
# def free_energy_and_grad_chunked(
#     vstate: MCMixedState,
#     operator: DiscreteOperator,
#     beta: Union[float, int],
#     chunk_size: int,
#     *,
#     mutable: CollectionFilter,
# ):
#     return free_energy_and_grad(vstate, operator, beta, None, mutable=mutable)


@free_energy_and_grad.dispatch
def free_energy_and_grad_chunked(
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    beta: Union[float, int],
    chunk_size: int,
    *,
    mutable: CollectionFilter
) -> Tuple[Stats, PyTree]:

    σσp = vstate.samples
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))

    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    args = Ô.get_conn_padded(σ)

    Ō, grads, new_model_state = _free_energy_and_grad_chunked(
        beta,
        local_values_op_op_cost_chunked,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        chunk_size,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σσp,
        σ,
        args,
    )

    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, grads

@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5))
def _free_energy_and_grad_chunked(
    beta: Union[float, int],
    local_values_kernel_chunked: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    chunk_size: int,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σσp: jnp.ndarray,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> Tuple[PyTree, PyTree]:

    logpsi = lambda w, σ: model_apply_fun(
        {"params": w, **model_state}, σ, mutable=mutable
    )

    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    n_samples = σσp.shape[0] * mpi.n_nodes
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    σp, mel = local_value_args

    O_locs = local_values_kernel_chunked(
        model_apply_fun,
        {"params": parameters, **model_state},
        σ,
        local_value_args,
        chunk_size=chunk_size,
    )

    O_loc = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_loc.reshape(σ_shape[:-1]).T)
    O_locs = O_locs.reshape(-1)  # added

    # The first part of the energy gradient: compute the vjp of logpsi
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(
        σp, σ
    )
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))  # added

    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))

    # Then compute the vjp.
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

        vjp_fun_chunked_σσp = nkjax.vjp_chunked(
            lambda w, σσp: model_apply_fun({"params": w, **model_state}, σσp),
            parameters,
            σσp,
            conjugate=True,
            chunk_size=chunk_size,
            chunk_argnums=1,
            nondiff_argnums=1,
        )
        new_model_state = None
    else:
        raise NotImplementedError

    der_loc_vals = vjp_fun_chunked(O_locs / n_samples_diag)[0]
    der_logs_diag_ave = vjp_fun_diag_chunked(jnp.ones(n_samples_diag) / n_samples_diag)[0]
    der_logs_ave = vjp_fun_chunked_σσp(jnp.ones(n_samples) / n_samples)[0]
    
    ## add two parts (energy, entropy) together
    grads = tree_map(
        lambda x, y, z: beta * (x - Ō.mean * y) + 2 * (z - y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    grads = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        grads,
        parameters,
    )

    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads), new_model_state