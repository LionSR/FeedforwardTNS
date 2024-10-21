import flax.linen as nn

import jax.numpy as jnp
from jax import vmap
from jax.nn.initializers import normal
from flax.linen.dtypes import promote_dtype
from netket.utils.types import DType, Array, NNInitFunc


class Jastrow(nn.Module):
    r"""
    Jastrow wave function :math:`\Psi(s) = \exp(\sum_{i \neq j} s_i W_{ij} s_j)`,
    where W is a symmetric matrix.

    The matrix W is treated as low triangular to avoid
    redundant parameters in the computation.
    """

    param_dtype: DType = jnp.complex128
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal()
    """Initializer for the weights."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, x_in: Array):
        nv = x_in.shape[-1]
        il = jnp.tril_indices(nv, k=-1)

        kernel = self.param("kernel", self.kernel_init, (nv * (nv - 1) // 2,), self.param_dtype)

        W = jnp.zeros((nv, nv), dtype=self.param_dtype).at[il].set(kernel)

        W, x_in = promote_dtype(W, x_in, dtype=None)
        y = jnp.einsum("...i,ij,...j", x_in, W, x_in)
        if self.log_mode:
            return y
        else:
            return jnp.exp(y)

        return y


class Jastrow_nobias(nn.Module):
    r"""
    Jastrow wave function :math:`\Psi(s) = \exp(\sum_{i} b_i s_i)*\exp(\sum_{ij} s_i W_{ij} s_j)`.

    The W matrix is stored as a non-symmetric matrix, and symmetrized
    during computation by doing :code:`W = W + W.T` in the computation.
    """

    param_dtype: DType = jnp.complex128
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, x_in: Array):
        nv = x_in.shape[-1]

        kernel = self.param("kernel", self.kernel_init, (nv, nv), self.param_dtype)
        kernel = kernel + kernel.T
        bias = self.param("bias", self.kernel_init, (nv), self.param_dtype)

        y = jnp.einsum("...i,ij,...j", x_in, kernel, x_in)
        y_bias = jnp.einsum("...i,i", x_in, bias)

        if self.log_mode:
            return y + y_bias
        else:
            return jnp.exp(y + y_bias)


class Jastrow_vmap(nn.Module):
    r"""
    Jastrow wave function :math:`\Psi(s) = \exp(\sum_{i} b_i s_i)*\exp(\sum_{ij} s_i W_{ij} s_j)`.

    The W matrix is stored as a non-symmetric matrix, and symmetrized
    during computation by doing :code:`W = W + W.T` in the computation.
    """

    param_dtype: DType = jnp.complex128
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, x):
        # sometimes we call this function with a 1D input, sometimes with a 2D.
        # We promote all inputs to 2D to make the following code simpler.
        x = jnp.atleast_2d(x)
        # We vmap along the 0-th axis of the input
        # This will automatically convert a function working on vectors to one working
        # on matrices.
        return vmap(self.evaluate_single, in_axes=(0))(x)

    def evaluate_single(self, x):
        nv = x.shape[-1]

        # We create the parameter v, which is a vector of length N_sites
        v_bias = self.param("visible_bias", self.kernel_init, (nv,), self.param_dtype)

        # The Jastrow matrix is a N_sites x N_sites complex-valued matrix
        W = self.param("kernel", self.kernel_init, (nv, nv), self.param_dtype)
        if self.log_mode:
            return x.T @ W @ x + jnp.dot(x, v_bias)
        else:
            return jnp.exp(x.T @ W @ x + jnp.dot(x, v_bias))
