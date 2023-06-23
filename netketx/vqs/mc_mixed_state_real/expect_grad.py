from typing import Callable, Tuple
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter

from .state import MCMixedStateReal
from netket.operator import DiscreteOperator
from netket.stats import Stats
from netket.utils.types import PyTree, Array

from .state import expect_and_grad_operator, expect_and_forces_operator


# Dispatch function for expectation and gradient operator without chunking
@expect_and_grad_operator.dispatch
def expect_and_grad_operator_nochunking(
    vstate: MCMixedStateReal,
    Ô: DiscreteOperator,
    chunk_size: None,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:
    Ō, Ō_grad = expect_and_forces_operator(vstate, Ô, None, mutable=mutable)

    Ō_grad = _force_to_grad(Ō_grad, vstate.parameters)
    return Ō, Ō_grad


# JIT compiled function to convert forces vector to observable gradient
@jax.jit
def _force_to_grad(Ō_grad, parameters):
    """
    Converts the forces vector F_k = cov(O_k, E_loc) to the observable gradient.
    In case of a complex target (which we assume to correspond to a holomorphic
    parametrization), this is the identity. For real-valued parameters, the gradient
    is 2 Re[F].
    """
    Ō_grad = jax.tree_map(
        lambda x, target: (x / 2 if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        Ō_grad,
        parameters,
    )
    return Ō_grad
