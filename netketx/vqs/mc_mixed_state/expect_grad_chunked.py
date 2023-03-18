from typing import Callable, Tuple
from netket.operator import DiscreteOperator

import jax
from jax import numpy as jnp
from flax.core.scope import CollectionFilter

from netket.stats import Stats
from netket.utils.types import PyTree, Array

from .state import MCMixedState
from .state import expect_and_grad_operator, expect_and_forces_operator

# @expect_and_grad_operator.dispatch
# def expect_and_grad_operator_chunked(
#     vstate: MCMixedState,
#     operator: DiscreteOperator,
#     chunk_size: int,
#     *args,
#     **kwargs,
# ):
#     # return expect_and_grad_operator(vstate, operator, chunk_size, *args, **kwargs)

#     # fallback to the non-chunked version
#     return expect_and_grad_operator(vstate, operator, None, *args, **kwargs)


@expect_and_grad_operator.dispatch
def expect_and_grad_operator_chunked(
    vstate: MCMixedState,
    Ô: DiscreteOperator,
    chunk_size: int,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    # print("chunked version")
    Ō, Ō_grad = expect_and_forces_operator(vstate, Ô, chunk_size, mutable=mutable)

    Ō_grad = _force_to_grad(Ō_grad, vstate.parameters)
    return Ō, Ō_grad


@jax.jit
def _force_to_grad(Ō_grad, parameters):
    """
    Converts the forces vector F_k = cov(O_k, E_loc) to the observable gradient.
    In case of a complex target (which we assume to correspond to a holomorphic
    parametrization), this is the identity. For real-valued parameters, the gradient
    is 2 Re[F].
    """
    Ō_grad = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        Ō_grad,
        parameters,
    )
    return Ō_grad
