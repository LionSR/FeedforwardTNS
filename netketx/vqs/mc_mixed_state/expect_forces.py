# Copyright 2021 The NetKet Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
    AbstractOperator,
    DiscreteOperator,
)

from netket.vqs.mc import (
    get_local_kernel_arguments,
    get_local_kernel,
)

from netket.vqs import MCMixedState

# from . import kernels
from .kernels import local_values_op_op_cost


def expect_and_forces_operator(  # noqa: F811
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:

    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    print("σ_shape is=", σ.shape)

    # σp, mels = Ô.get_conn_padded(σ)
    args = Ô.get_conn_padded(σ)
    
    Ō, Ō_grad, new_model_state = _forces_expect_hermitian(
        local_values_op_op_cost,
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
        # σp,
        # mels,
    )

    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def _forces_expect_hermitian(
    local_values_kernel: Callable,
    model_apply_fun: Callable,
    model_apply_fun_diag: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
    # σp: jnp.ndarray,
    # mels: jnp.ndarray,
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
        partial(local_values_kernel, logpsi),
        in_axes=(None, 0, 0, 0),
        out_axes=0,
    )
    # O_locs = local_values_vmap(parameters, σ, σp, mels)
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

    Ō_grad = jax.tree_map(lambda x, y: x - Ō.mean * y, der_loc_vals, der_logs_diag_ave)

    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad), new_model_state
