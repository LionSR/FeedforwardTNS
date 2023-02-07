from netket.operator import DiscreteOperator

import jax
from jax import numpy as jnp
from flax.core.scope import CollectionFilter

from .state import MCMixedState
from .state import expect_and_grad_operator


# fallback to the non-chunked version
@expect_and_grad_operator.dispatch
def expect_and_grad_operator_chunked(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    chunk_size: int,
    *args,
    **kwargs,
):
    return expect_and_grad_operator(vstate, operator, None, *args, **kwargs)