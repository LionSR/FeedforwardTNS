from typing import Union, Any
import jax.numpy as jnp
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import DiscreteHilbert, HomogeneousHilbert
from netket.jax import dtype_complex


class EPDO_1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    width: int = 3
    """The width of the entangled plaquette kernel."""
    strides: int = 1
    """The stride of the entangled plaquette."""
    dilation: int = 1
    """The dilation applied to the input."""
    kraus_dim: int = 2
    """The Kraus dimension of each entangled plaquette."""
    param_dtype: DType = jnp.float64
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    @nn.compact
    def __call__(self, x: Array):
        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        xr, xc = jnp.split(x, 2, axis=-1)

        xr_indices = self.hilbert.states_to_local_indices(xr)
        xc_indices = self.hilbert.states_to_local_indices(xc)
        xr_indices = jnp.expand_dims(xr_indices, axis=-1)
        xc_indices = jnp.expand_dims(xc_indices, axis=-1)

        N = self.hilbert.size
        d = self.hilbert.local_size
        w = self.width
        D = self.kraus_dim

        EPS_shape = (N - w + self.strides, d**w, D)

        initializer = normal(stddev=1 / jnp.sqrt(d**w))
        EPS = self.param("EPS", initializer, EPS_shape, self.param_dtype)

        dn = lax.conv_dimension_numbers(xr_indices.shape, (w, 1, 1), ("NWC", "WIO", "NWC"))

        outr = lax.conv_general_dilated_patches(
            xr_indices,
            (w,),
            (self.strides,),
            "VALID",
            (self.dilation,),
            (self.dilation,),
            dn,
        )
        outc = lax.conv_general_dilated_patches(
            xc_indices,
            (w,),
            (self.strides,),
            "VALID",
            (self.dilation,),
            (self.dilation,),
            dn,
        )

        two_powered = 2 ** jnp.arange(w)[::-1]
        outr = outr.dot(two_powered)
        outc = outc.dot(two_powered)

        def select_tensor(tensor, index):
            return tensor[index.astype(int), :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        selected_tensors_r = vmap(select_all_tensors, (None, 0))(EPS, outr)
        selected_tensors_c = vmap(select_all_tensors, (None, 0))(EPS, outc)
        y = jnp.einsum("ijk,ijk->ij", selected_tensors_r, jnp.conj(selected_tensors_c))
        y = y.astype(dtype_complex(self.param_dtype))
        log_psi = jnp.sum(jnp.log(y), axis=-1)
        return log_psi
