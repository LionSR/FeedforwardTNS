from typing import List, Optional, Sequence, Tuple, Union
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

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class _EPDOFirstLayer(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    kernel_size: Sequence[int]
    strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    input_dilation: Union[None, int, Sequence[int]] = 1
    kernel_dilation: Union[None, int, Sequence[int]] = 1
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
        N = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim_out
        Χ = self.kraus_dim

        bond_dim_in = 1

        if isinstance(self.kernel_size, int):
            raise TypeError("Expected Conv kernel_size to be a" " tuple/list of integers (eg.: [3, 3]) but got" f" {self.kernel_size}.")
        else:
            kernel_size = tuple(self.kernel_size)
        ndim_kernel = len(kernel_size)

        def maybe_broadcast(x: Optional[Union[int, Sequence[int]]]) -> Tuple[int, ...]:
            if x is None:
                # backward compatibility with using None as sentinel for
                # broadcast 1
                x = 1
            if isinstance(x, int):
                return (x,) * len(self.kernel_size)
            return tuple(x)

        # self.strides or (1,) * (inputs.ndim - 2)
        strides = maybe_broadcast(self.strides)
        input_dilation = maybe_broadcast(self.input_dilation)
        kernel_dilation = maybe_broadcast(self.kernel_dilation)

        kernel_total_size = prod(kernel_size)
        EPDO_dim = d**kernel_total_size

        x_shape = x.shape
        x = x.reshape([-1, N, 2], order="F")

        qn_x = self.hilbert.states_to_local_indices(x)
        if ndim_kernel == 1:
            pass
        elif ndim_kernel == 2:
            L = isqrt(N)  # currently only support square lattice
            qn_x = qn_x.reshape(x_shape[0], L, L, 2)

        padding_lax = canonicalize_padding(self.padding, len(kernel_size))
        if padding_lax == "CIRCULAR":
            kernel_size_dilated = [(k - 1) * d + 1 for k, d in zip(kernel_size, kernel_dilation)]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = zero_pad + [((k - 1) // 2, k // 2) for k in kernel_size_dilated] + [(0, 0)]
            qn_x = jnp.pad(qn_x, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(qn_x.shape)

        if self.shared_weights:
            # One shared EPDO kernel for all spins in the output.
            EPDO_shape = (EPDO_dim, D, Χ)
        else:
            conv_output_shape = eval_shape(
                lambda lhs, rhs: lax.conv_general_dilated(
                    lhs=lhs,
                    rhs=rhs,
                    window_strides=strides,
                    padding=padding_lax,
                    lhs_dilation=input_dilation,
                    rhs_dilation=kernel_dilation,
                    dimension_numbers=dimension_numbers,
                    feature_group_count=2,
                ),
                qn_x,
                ShapedArray(kernel_size + (bond_dim_in, 2), qn_x.dtype),
            ).shape

            # One (unshared) convolutional kernel per each pixel in the output.
            EPDO_shape = conv_output_shape[1:-1] + (EPDO_dim, D, Χ)

        # initializer = normal(stddev=1 / jnp.sqrt(EPDO_dim))

        iden_EPDO = jnp.ones(EPDO_shape, dtype=self.param_dtype)
        EPDO_tensors = self.param("EPDO_first", self.kernel_init, EPDO_shape, self.param_dtype) + iden_EPDO

        kernel_shared_shape = kernel_size + (bond_dim_in, 2)
        d_powered = d ** jnp.arange(kernel_total_size, dtype=jnp.int32)[::-1]
        kernel_shared = jnp.tile(d_powered, 2).reshape(kernel_shared_shape, order="F")

        idx_patches = lax.conv_general_dilated(
            lhs=qn_x,
            rhs=kernel_shared,
            window_strides=strides,
            padding=padding_lax,
            lhs_dilation=input_dilation,
            rhs_dilation=kernel_dilation,
            dimension_numbers=dimension_numbers,
            feature_group_count=2,
            preferred_element_type=jnp.float32,
            # preferred_element_type=jnp.int32,
        )

        # faster when running on cpu
        # idx_patches = idx_patches.astype(jnp.int32)

        idx_patches_r = idx_patches[..., 0]
        idx_patches_c = idx_patches[..., 1]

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
