"""Raw ratios for NetKet's local-estimator and expectation machinery."""

import jax.numpy as jnp
from netket import jax as nkjax
from netket.operator import DiscreteJaxOperator, DiscreteOperator, Squared
from netket.vqs.mc import get_local_kernel

from .state import MCStatePsi


def local_value_kernel(psi, variables, samples, args, *, chunk_size=None):
    connected, elements = args
    # NetKet flattens the chains in samples, but not in the padded connections.
    sites = samples.shape[-1]
    evaluate = nkjax.apply_chunked(psi, in_axes=(None, 0), chunk_size=chunk_size)
    values = evaluate(variables, samples)
    neighbours = evaluate(variables, connected.reshape(-1, sites))
    terms = elements.reshape(len(samples), -1) * neighbours.reshape(len(samples), -1)
    return jnp.sum(terms / values[:, None], axis=-1)


def local_value_kernel_jax(psi, variables, samples, op, *, chunk_size=None):
    def evaluate(variables, batch, op):
        return local_value_kernel(psi, variables, batch, op.get_conn_padded(batch))

    return nkjax.apply_chunked(
        evaluate, in_axes=(None, 0, None), chunk_size=chunk_size
    )(variables, samples, op)


def local_value_squared_kernel(psi, variables, samples, args, *, chunk_size=None):
    values = local_value_kernel(psi, variables, samples, args, chunk_size=chunk_size)
    return jnp.abs(values) ** 2


@get_local_kernel.dispatch_multi(
    (MCStatePsi, DiscreteOperator), (MCStatePsi, DiscreteOperator, int)
)
def _discrete(state, op, chunk_size=None):
    return local_value_kernel


@get_local_kernel.dispatch_multi(
    (MCStatePsi, DiscreteJaxOperator), (MCStatePsi, DiscreteJaxOperator, int)
)
def _jax(state, op, chunk_size=None):
    return local_value_kernel_jax


@get_local_kernel.dispatch_multi((MCStatePsi, Squared), (MCStatePsi, Squared, int))
def _squared(state, op, chunk_size=None):
    return local_value_squared_kernel
