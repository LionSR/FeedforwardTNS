from typing import Sequence, Union

import jax.numpy as jnp
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal

from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex


class EPDO_1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    width: int = 3
    """The width of the EntangledPlaquette kernel."""
    window_strides: Union[None, int, Sequence[int]] = 1
    """The stride of the EntangledPlaquettes."""
    dilation: int = 1
    """The dilation applied to the input."""
    kraus_dim: int = 2
    """The Kraus dimension of each EntangledPlaquettes."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

    @nn.compact
    def __call__(self, x: Array):
        N, d, w, Χ = self.hilbert.size, self.hilbert.local_size, self.width, self.kraus_dim

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        xr, xc = jnp.split(x, 2, axis=-1)

        qn_xr = self.hilbert.states_to_local_indices(xr)
        qn_xc = self.hilbert.states_to_local_indices(xc)

        qn_xr = jnp.expand_dims(qn_xr, axis=-1)
        qn_xc = jnp.expand_dims(qn_xc, axis=-1)

        qn_xr = jnp.asarray(qn_xr, dtype=jnp.int8)
        qn_xc = jnp.asarray(qn_xc, dtype=jnp.int8)

        EPDO_shape = (N - w + self.window_strides, d**w, Χ)

        initializer = normal(stddev=1 / jnp.sqrt(d**w))
        EPDO_tensors = self.param("EPDO_tensors", initializer, EPDO_shape, self.param_dtype)

        dn = lax.conv_dimension_numbers(qn_xr.shape, (w, 1, 1), ("NWC", "WIO", "NWC"))

        patches_r = lax.conv_general_dilated_patches(
            qn_xr,
            (w,),
            (self.window_strides,),
            "VALID",
            (self.dilation,),
            (self.dilation,),
            dn,
        )
        patches_c = lax.conv_general_dilated_patches(
            qn_xc,
            (w,),
            (self.window_strides,),
            "VALID",
            (self.dilation,),
            (self.dilation,),
            dn,
        )

        two_powered = 2 ** jnp.arange(w)[::-1]
        idx_patches_r = patches_r.dot(two_powered)
        idx_patches_c = patches_c.dot(two_powered)

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        selected_tensors_r = vmap(select_all_tensors, (None, 0))(EPDO_tensors, idx_patches_r)
        selected_tensors_c = vmap(select_all_tensors, (None, 0))(EPDO_tensors, idx_patches_c)
        ρs = jnp.einsum("ijk,ijk->ij", selected_tensors_r, jnp.conj(selected_tensors_c))
        if self.log_mode:
            ρs = ρs.astype(dtype_complex(self.param_dtype))
            log_ρ = jnp.sum(jnp.log(ρs), axis=-1)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=-1)
            return ρ
