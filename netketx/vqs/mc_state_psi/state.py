from netket.vqs import MCState as MCState
from netketx import nn
import jax.numpy as jnp


class MCStatePsi(MCState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def to_array(self, normalize: bool = True) -> jnp.ndarray:
        return nn.to_array(
            self.hilbert,
            self._apply_fun,
            self.variables,
            normalize=normalize,
            chunk_size=self.chunk_size,
        )
