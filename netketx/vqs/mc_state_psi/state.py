import jax.numpy as jnp
from flax import serialization
from netket.vqs import MCState
from netket.vqs.mc.mc_state.state import deserialize_MCState, serialize_MCState

from netketx import nn


class MCStatePsi(MCState):
    """Pure state of a legacy model that returns ψ(s) instead of its logarithm."""

    def to_array(self, normalize: bool = True) -> jnp.ndarray:
        return nn.to_array(
            self.hilbert,
            self._apply_fun,
            self.variables,
            normalize=normalize,
            chunk_size=self.chunk_size,
        )


# Flax looks serializers up by exact type, so subclasses register their own.
serialization.register_serialization_state(
    MCStatePsi, serialize_MCState, deserialize_MCState
)
