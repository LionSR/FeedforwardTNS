from typing import List, Sequence, Tuple, Union
import jax.numpy as jnp
import jax
from jax import lax
from jax import vmap

from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import HomogeneousHilbert

from math import isqrt, prod

from jax import eval_shape
from jax.core import ShapedArray

# Need to know the spatial output shape of a standard convolution to
# create the unshared EntanglePlaquettes kernel.

from flax.linen.linear import canonicalize_padding, _conv_dimension_numbers

from netketx.models import maybe_broadcast

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class _EPDOFirstLayer(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    filter_shape: Sequence[int]
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    bond_dim_out: int = 2
    kraus_dim: int = 2
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""

    @property
    def shared_weights(self) -> bool:
        """Defines whether weights are shared or not between different pixels.

        Returns:
          `True` to use shared weights in EntanglePlaquettes (regular EntanglePlaquettes).
          `False` to use different weights at different pixels, a.k.a.
          "locally connected layer", "unshared EntanglePlaquettes", or "local EntanglePlaquettes".

        """
        ...

    @nn.compact
    def __call__(self, x: Array):
        d = self.hilbert.local_size
        D = self.bond_dim_out
        Χ = self.kraus_dim
        N = self.hilbert.size

        bond_dim_in = 1

        if isinstance(self.filter_shape, int):
            raise TypeError("Expected Conv filter_shape to be a" " tuple/list of integers (eg.: [3, 3]) but got" f" {self.filter_shape}.")
        else:
            filter_shape = tuple(self.filter_shape)
        ndim_kernel = len(filter_shape)

        # self.stride or (1,) * (inputs.ndim - 2)
        window_strides = maybe_broadcast(self.window_strides, self.filter_shape)
        lhs_dilation = maybe_broadcast(self.lhs_dilation, self.filter_shape)
        rhs_dilation = maybe_broadcast(self.rhs_dilation, self.filter_shape)

        kernel_total_size = prod(filter_shape)
        EPDO_dim = d**kernel_total_size

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        xr, xc = jnp.split(x, 2, axis=-1)

        qn_xr = self.hilbert.states_to_local_indices(xr)
        qn_xc = self.hilbert.states_to_local_indices(xc)
        if ndim_kernel == 1:
            qn_xr = jnp.expand_dims(qn_xr, axis=-1)
            qn_xc = jnp.expand_dims(qn_xc, axis=-1)
        elif ndim_kernel == 2:
            L = isqrt(N)  # currently only support square lattice
            qn_xr = qn_xr.reshape(x_shape[0], L, L, 1)
            qn_xc = qn_xc.reshape(x_shape[0], L, L, 1)

        qn_xr = jnp.asarray(qn_xr, dtype=jnp.int8)
        qn_xc = jnp.asarray(qn_xc, dtype=jnp.int8)

        padding_lax = canonicalize_padding(self.padding, len(filter_shape))
        if padding_lax == "CIRCULAR":
            filter_shape_dilated = [(k - 1) * d + 1 for k, d in zip(filter_shape, rhs_dilation)]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = zero_pad + [((k - 1) // 2, k // 2) for k in filter_shape_dilated] + [(0, 0)]
            qn_xr = jnp.pad(qn_xr, pads, mode="wrap")
            qn_xc = jnp.pad(qn_xc, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(qn_xr.shape)

        if self.shared_weights:
            # One shared EPDO kernel for all spins in the output.
            EPDO_shape = (EPDO_dim, D, Χ)
        else:
            conv_output_shape = eval_shape(
                lambda lhs, rhs: lax.conv_general_dilated(
                    lhs=lhs,
                    rhs=rhs,
                    window_strides=window_strides,
                    padding=padding_lax,
                    lhs_dilation=lhs_dilation,
                    rhs_dilation=rhs_dilation,
                    dimension_numbers=dimension_numbers,
                ),
                qn_xr,
                ShapedArray(filter_shape + (bond_dim_in, D), qn_xr.dtype),
            ).shape

            # One (unshared) convolutional kernel per each pixel in the output.
            EPDO_shape = conv_output_shape[1:-1] + (EPDO_dim, D, Χ)

        # initializer = normal(stddev=1 / jnp.sqrt(EPDO_dim))

        iden_EPDO = jnp.ones(EPDO_shape, dtype=self.param_dtype)
        EPDO_tensors = self.param("EPDO_first", self.kernel_init, EPDO_shape, self.param_dtype) + iden_EPDO

        patches_r = lax.conv_general_dilated_patches(
            qn_xr,
            filter_shape,
            window_strides,
            padding_lax,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
        )

        patches_c = lax.conv_general_dilated_patches(
            qn_xc,
            filter_shape,
            window_strides,
            padding_lax,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
        )

        d_powered = d ** jnp.arange(kernel_total_size)[::-1]
        idx_patches_r = patches_r.dot(d_powered)
        idx_patches_c = patches_c.dot(d_powered)

        if ndim_kernel == 1:
            select_all_tensors = select_all_tensors_1d
            einsum_pattern = "ijmk,ijnk->ijmn"
        elif ndim_kernel == 2:
            select_all_tensors = select_all_tensors_2d
            einsum_pattern = "ipqmk,ipqnk->ipqmn"

        select_tensors = select_tensor if self.shared_weights else select_all_tensors

        selected_tensors_r = vmap(select_tensors, (None, 0))(EPDO_tensors, idx_patches_r)
        selected_tensors_c = vmap(select_tensors, (None, 0))(EPDO_tensors, idx_patches_c)

        out = jnp.einsum(einsum_pattern, selected_tensors_r, jnp.conj(selected_tensors_c))

        return out


class EPDOFirstLayer(_EPDOFirstLayer):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return False


class EPDOSharedFirstLayer(_EPDOFirstLayer):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True


@jax.jit
def select_tensor(tensor, index):
    return tensor[index, :, :]


@jax.jit
def select_all_tensors_1d(all_tensors, indices):
    return vmap(select_tensor)(all_tensors, indices)


@jax.jit
def select_all_tensors_2d(all_tensors, indices):
    return vmap(vmap(select_tensor))(all_tensors, indices)
