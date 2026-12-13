"""Raw density ratios, using NetKet's diagonal and doubled sample supports."""

import jax.numpy as jnp
from netket.operator import (
    AbstractSuperOperator,
    DiscreteJaxOperator,
    DiscreteOperator,
    Squared,
)
from netket.vqs.mc import get_local_kernel

from ..mc_state_psi.kernels import local_value_kernel, local_value_squared_kernel
from .state import MCMixedStateRho


def local_value_op_op_cost_batch(rho, variables, samples, args, *, chunk_size=None):
    connected, elements = args
    connected = connected.reshape(len(samples), -1, samples.shape[-1])
    pairs = jnp.concatenate(
        (connected, jnp.broadcast_to(samples[:, None, :], connected.shape)), axis=-1
    )
    diagonal = jnp.concatenate((samples, samples), axis=-1)
    return local_value_kernel(
        rho, variables, diagonal, (pairs, elements), chunk_size=chunk_size
    )


@get_local_kernel.dispatch_multi(
    (MCMixedStateRho, DiscreteOperator),
    (MCMixedStateRho, DiscreteOperator, int),
    (MCMixedStateRho, DiscreteJaxOperator),
    (MCMixedStateRho, DiscreteJaxOperator, int),
)
def _physical(state, op, chunk_size=None):
    return local_value_op_op_cost_batch


@get_local_kernel.dispatch_multi(
    (MCMixedStateRho, AbstractSuperOperator),
    (MCMixedStateRho, AbstractSuperOperator, int),
)
def _doubled(state, op, chunk_size=None):
    return local_value_kernel


@get_local_kernel.dispatch_multi(
    (MCMixedStateRho, Squared[AbstractSuperOperator]),
    (MCMixedStateRho, Squared[AbstractSuperOperator], int),
)
def _squared(state, op, chunk_size=None):
    return local_value_squared_kernel
