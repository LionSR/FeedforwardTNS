from typing import Union, Any
from flax import linen as nn

import jax.numpy as jnp

from jax import vmap
from jax.nn.initializers import normal, constant
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import AbstractHilbert
from netket.jax import dtype_complex


class SBSDiagonal(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    num_strings: int = 1
    """The number of strings"""
    bond_dim: Union[float, int] = 3
    """Virtual dimension of the MPDO tensors."""
    param_dtype: DType = jnp.complex128
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    @nn.compact
    def __call__(self, x: Array):
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        qn_x = self.hilbert.states_to_local_indices(x)

        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        iden_tensors = jnp.ones((self.num_strings, N, d, D), dtype=self.param_dtype)
        all_tensors = (
            self.param(
                "tensor",
                self.kernel_init,
                (self.num_strings, N, d, D),
                self.param_dtype,
            )
            + iden_tensors
        )

        def select_tensor(tensor, index):
            return tensor[index]

        def psi_all_tensors(all_tensors, indices):
            return jnp.sum(
                jnp.prod(
                    vmap(vmap(select_tensor), (0, None))(all_tensors, indices), axis=-2
                ),
                axis=-1,
            )

        y = vmap(psi_all_tensors, (None, 0))(all_tensors, qn_x)
        y = y.astype(dtype_complex(self.param_dtype))
        log_ψ = jnp.sum(jnp.log(y), axis=-1)
        return log_ψ
