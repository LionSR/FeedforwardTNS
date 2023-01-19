from typing import Callable, Tuple, Union
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

import numpy as np

# from netket.vqs import MCMixedState
from .state import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree, Array

from .kernels import local_values_op_op_cost

# from netketx.vqs import finite_energy_and_grad
from .state import finite_energy_and_grad

@finite_energy_and_grad.dispatch
def finite_energy_and_grad_nochunking(
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    Etarget: Union[float, int],
    lamda: Union[float, int],
    chunk_size: None,
    *,
    mutable: CollectionFilter,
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

    Ō, grads, new_model_state = _finite_energy_and_grad_nochunking(
        Etarget,
        lamda,
        local_values_op_op_cost,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σσp,
        σ,
        args
    )

    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, grads


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5))
def _finite_energy_and_grad_nochunking(
    Etarget: Union[float, int],
    lamda: Union[float, int],
    local_values_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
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

    local_values_vmap = jax.vmap(
        partial(local_values_kernel, logpsi),
        in_axes=(None, 0, 0),
        out_axes=0,
    )

    O_locs = local_values_vmap(parameters, σ, local_value_args)
    O_loc = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_loc.reshape(σ_shape[:-1]).T)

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
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σ_σp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_loc_vals = vjp_fun(O_locs / n_samples_diag)[0]

    # The second part of the energy gradient: compute the vjp of logpsi_diag
    _, vjp_fun_diag, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun_diag(
            {"params": w, **model_state}, σ, mutable=mutable
        ),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]

    # the first part of the entropy gradient
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σσp, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )
    new_model_state = new_model_state[0] if is_mutable else None
    der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]

    ## add two parts (energy, entropy) together
    # Ōmean = Ō.mean.real
    # print("E=", E, "Ōmean=", Ōmean)

    grads = tree_map(
        lambda x, y, z: 2 * (z - y)
        + lamda**2 * (Ō.mean - Etarget) * (x - Ō.mean * y),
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
