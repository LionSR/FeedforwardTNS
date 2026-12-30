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

"""Vectors and matrices of models that return amplitudes, not their logarithms."""

from collections.abc import Callable

import jax.numpy as jnp
from netket import config
from netket import jax as nkjax
from netket.hilbert import DoubledHilbert
from netket.jax.sharding import distribute_to_devices_along_axis, extract_replicated
from netket.utils import get_afun_if_module
from netket.utils.types import Array, PyTree


def to_array(
    hilbert, apply_fun, variables, *, normalize=True, allgather=True, chunk_size=None
):
    """The amplitudes of all basis states, by default as a vector of norm one."""
    states = hilbert.all_states()
    if config.netket_sharding:
        states, mask = distribute_to_devices_along_axis(
            states, pad=True, pad_value=states[0]
        )
    apply = nkjax.apply_chunked(
        get_afun_if_module(apply_fun), in_axes=(None, 0), chunk_size=chunk_size
    )
    values = apply(variables, states)
    if config.netket_sharding and mask is not None:
        values = jnp.where(mask, values, 0)
    if normalize:
        values = values / jnp.linalg.norm(values)
    if allgather and config.netket_sharding:
        values = extract_replicated(values)
    return values[: hilbert.n_states]


def to_matrix(
    hilbert: DoubledHilbert,
    machine: Callable[[PyTree, Array], Array],
    params: PyTree,
    *,
    normalize: bool = True,
    chunk_size: int | None = None,
) -> Array:
    """The matrix ρ(s, s') of a model on pairs (s, s'), by default with trace one."""
    if not hilbert.is_indexable:
        raise RuntimeError("The hilbert space is not indexable")

    psi = to_array(hilbert, machine, params, normalize=False, chunk_size=chunk_size)

    L = hilbert.physical.n_states
    rho = psi.reshape((L, L))
    if normalize:
        trace = jnp.trace(rho)
        rho /= trace

    return rho
