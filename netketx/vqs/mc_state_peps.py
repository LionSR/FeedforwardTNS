"""Local estimators that a PEPS computes itself, reusing its boundary environments."""

from functools import lru_cache
from math import isqrt

from flax import serialization
from netket import jax as nkjax
from netket.operator import DiscreteOperator
from netket.utils import HashablePartial
from netket.vqs import MCState
from netket.vqs.mc import check_hilbert, get_local_kernel, get_local_kernel_arguments
from netket.vqs.mc.mc_state.state import deserialize_MCState, serialize_MCState

from netketx.models.peps_env import patch_terms


class MCStatePEPS(MCState):
    """Pure state of a PEPS that estimates local operators from reused environments.

    An operator whose terms each fit in a 2 x 2 plaquette is handed to the model's
    ``local_estimators``, which contracts the environments of a sample once for all
    terms. Any other operator is estimated from its connected configurations, as by
    :class:`netket.vqs.MCState`. Gradients still differentiate the model itself.
    """


# Flax looks serializers up by exact type, so subclasses register their own.
serialization.register_serialization_state(
    MCStatePEPS, serialize_MCState, deserialize_MCState
)


@lru_cache(maxsize=64)
def _patches(op, L):
    """The operator as matrices per patch, or None if a term fits no plaquette."""
    if not hasattr(op, "acting_on") and not hasattr(op, "to_local_operator"):
        return None
    try:
        return patch_terms(op, L)
    except NotImplementedError:
        return None


def _terms(state, op):
    return _patches(op, isqrt(state.hilbert.size))


def _estimators(model, logpsi, variables, samples, terms, *, chunk_size=None):
    def estimate(variables, samples, terms):
        return model.apply(variables, samples, terms, method=model.local_estimators)

    return nkjax.apply_chunked(
        estimate, in_axes=(None, 0, None), chunk_size=chunk_size
    )(variables, samples, terms)


# The precedence settles the tie with NetKet's kernels of specific operators.
@get_local_kernel_arguments.dispatch(precedence=1)
def _arguments(state: MCStatePEPS, op: DiscreteOperator):
    if (terms := _terms(state, op)) is None:
        return get_local_kernel_arguments.invoke(MCState, type(op))(state, op)
    check_hilbert(state.hilbert, op.hilbert)
    return state.samples, terms


@get_local_kernel.dispatch(precedence=1)
def _kernel(state: MCStatePEPS, op: DiscreteOperator):
    if _terms(state, op) is None:
        return get_local_kernel.invoke(MCState, type(op))(state, op)
    return HashablePartial(_estimators, state.model)


@get_local_kernel.dispatch(precedence=1)
def _kernel_chunked(state: MCStatePEPS, op: DiscreteOperator, chunk_size: int):
    if _terms(state, op) is None:
        return get_local_kernel.invoke(MCState, type(op), int)(state, op, chunk_size)
    return HashablePartial(_estimators, state.model)
