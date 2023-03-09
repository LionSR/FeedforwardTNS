import flax.linen as nn
import jax.numpy as jnp
from jax.nn.initializers import normal

from netket.utils.types import DType, Array, NNInitFunc

class Jastrow(nn.Module):
    r"""
    Jastrow wave function :math:`\Psi(s) = \exp(\sum_{i} b_i s_i)*\exp(\sum_{ij} s_i W_{ij} s_j)`.

    The W matrix is stored as a non-symmetric matrix, and symmetrized
    during computation by doing :code:`W = W + W.T` in the computation.
    """

    param_dtype: DType = jnp.complex128
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    @nn.compact
    def __call__(self, x_in: Array):
        nv = x_in.shape[-1]

        kernel = self.param("kernel", self.kernel_init, (nv, nv), self.param_dtype)
        kernel = kernel + kernel.T
        bias = self.param("bias", self.kernel_init, (nv), self.param_dtype)

        y = jnp.einsum("...i,ij,...j", x_in, kernel, x_in)
        y_bias = jnp.einsum("...i,i", x_in, bias)

        return y + y_bias