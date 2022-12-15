from typing import Union, Any
from flax import linen as nn

import jax.numpy as jnp

from jax import vmap
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import AbstractHilbert


class nonlocal_dSBS(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    param_dtype: DType = jnp.complex128
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal()
    """Initializer for the weights."""
    alpha: Union[float, int] = 2
    bond_dim: Union[float, int] = 3

    def setup(self):
        self.features = int(self.alpha * self.hilbert.size)

    @nn.compact
    def __call__(self, x: Array):
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        x_indices = self.hilbert.states_to_local_indices(x)

        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        A_init = normal(stddev=1 / jnp.sqrt(self.bond_dim))
        # A_init = normal()
        kernel = self.param("A", A_init, (self.features, N, d, D), self.param_dtype)

        def select_tensor(tensor, index):
            return tensor[index.astype(int)]

        def logpsi_all_tensors(all_tensors, indices):
            return jnp.sum(
                jnp.prod(
                    vmap(vmap(select_tensor), (0, None))(all_tensors, indices), axis=-2
                )
            )

        y = vmap(logpsi_all_tensors, (None, 0))(kernel, x_indices)
        return y
