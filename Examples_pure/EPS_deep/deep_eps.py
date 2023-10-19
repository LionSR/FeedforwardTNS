from typing import Union, List, Sequence, Tuple

import jax.numpy as jnp
import jax
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal

from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex

from jax import eval_shape
from jax.core import ShapedArray

# Need to know the spatial output shape of a standard convolution to
# create the unshared EntanglePlaquettes kernel.

from flax.linen.linear import canonicalize_padding, _conv_dimension_numbers
from math import isqrt, prod

from netketx.models import maybe_broadcast

import string

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


@jax.jit
def select_tensor(tensor, index):
    return tensor[index, :]


@jax.jit
def select_all_tensors_1d(all_tensors, indices):
    return vmap(select_tensor)(all_tensors, indices)


@jax.jit
def select_all_tensors_2d(all_tensors, indices):
    return vmap(vmap(select_tensor))(all_tensors, indices)


@jax.jit
def contract_tensor(tensor, vecs):
    # Number of vectors
    n = vecs.shape[0]

    # Generate indices for einsum.
    indices = string.ascii_lowercase[:n]

    # For n=3, this would generate 'zabc,a,b,c->z' for a tensor with an extra dim
    # or 'abc,a,b,c->' without an extra dim
    if len(tensor.shape) == n:
        einsum_pattern = f"{''.join(indices)},{','.join(indices)}->"
    else:
        extra_dim = "z"
        einsum_pattern = f"{extra_dim}{''.join(indices)},{','.join(indices)}->{extra_dim}"
        # einsum_pattern = f"{''.join(indices)}{extra_dim},{','.join(indices)}->{extra_dim}"

    # Apply einsum for the contraction
    result = jnp.einsum(einsum_pattern, tensor, *vecs)

    return result


@jax.jit
def contract_all_tensors_1d(all_tensors, vecs):
    return vmap(contract_tensor)(all_tensors, vecs)


@jax.jit
def contract_all_tensors_2d(all_tensors, vecs):
    return vmap(vmap(contract_tensor))(all_tensors, vecs)


@jax.jit
def contract_all_tensors_shared_1d(all_tensors, vecs):
    return vmap(contract_tensor, (None, 0))(all_tensors, vecs)


@jax.jit
def contract_all_tensors_shared_2d(all_tensors, vecs):
    return vmap(vmap(contract_tensor, (None, 0)), (None, 0))(all_tensors, vecs)


class _EPSFirstLayer(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim_out: int
    """Number of output features."""
    filter_shape: Sequence[int]
    """Size of the EntanglePlaquette kernel."""
    window_strides: Union[None, int, Sequence[int]] = 1
    """Stride of the EntanglePlaquettes."""
    padding: PaddingLike = "VALID"
    """Padding mode for the EntanglePlaquettes."""
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    """Dilation rate for input of the EntanglePlaquettes."""
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    """Dilation rate for kernel of the EntanglePlaquettes."""
    param_dtype: DType = jnp.float64
    """Data type of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the EntanglePlaquette kernel."""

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
        bond_dim_in = 1
        bond_dim_out = self.bond_dim_out

        if isinstance(self.filter_shape, int):
            raise TypeError("Expected Conv filter_shape to be a" " tuple/list of integers (eg.: [3, 3]) but got" f" {self.filter_shape}.")
        else:
            filter_shape = tuple(self.filter_shape)
        ndim_kernel = len(filter_shape)
        kernel_total_size = prod(filter_shape)

        # self.stride or (1,) * (inputs.ndim - 2)
        window_strides = maybe_broadcast(self.window_strides, self.filter_shape)
        lhs_dilation = maybe_broadcast(self.lhs_dilation, self.filter_shape)
        rhs_dilation = maybe_broadcast(self.rhs_dilation, self.filter_shape)

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        qn_x = self.hilbert.states_to_local_indices(x)

        if ndim_kernel == 1:
            inputs = jnp.expand_dims(qn_x, axis=-1)
        elif ndim_kernel == 2:  # 2D
            L = isqrt(N)  # currently only support square lattice
            inputs = qn_x.reshape(x_shape[0], L, L, 1)

        padding_lax = canonicalize_padding(self.padding, len(filter_shape))
        if padding_lax == "CIRCULAR":
            filter_shape_dilated = [(k - 1) * d + 1 for k, d in zip(filter_shape, rhs_dilation)]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = zero_pad + [((k - 1) // 2, k // 2) for k in filter_shape_dilated] + [(0, 0)]
            inputs = jnp.pad(inputs, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(inputs.shape)
        EPS_dim = d**kernel_total_size

        if self.shared_weights:
            # One shared EPS kernel for all spins in the output.
            EPS_shape = (EPS_dim, bond_dim_out)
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
                inputs,
                ShapedArray(filter_shape + (bond_dim_in, 1), inputs.dtype),
            ).shape

            # One (unshared) convolutional kernel per each pixel in the output.
            EPS_shape = conv_output_shape[1:-1] + (EPS_dim, bond_dim_out)

        # initializer = normal(stddev=1 / jnp.sqrt(EPS_dim))
        # EPS_tensors = self.param("EPS_first", initializer, EPS_shape, self.param_dtype) + iden_EPS
        iden_EPS = jnp.ones(EPS_shape, dtype=self.param_dtype)
        EPS_tensors = self.param("EPS_first", self.kernel_init, EPS_shape, self.param_dtype) + iden_EPS

        filter_shared_shape = filter_shape + (bond_dim_in, 1)
        d_powered = d ** jnp.arange(kernel_total_size, dtype=jnp.int32)[::-1]
        filter_shared = d_powered.reshape(filter_shared_shape)

        idx_patches = lax.conv_general_dilated(
            lhs=inputs,
            rhs=filter_shared,
            window_strides=window_strides,
            padding=padding_lax,
            lhs_dilation=lhs_dilation,
            rhs_dilation=rhs_dilation,
            dimension_numbers=dimension_numbers,
            preferred_element_type=jnp.float32,
            # preferred_element_type=jnp.int32,
        )
        idx_patches = jnp.squeeze(idx_patches, axis=-1)
        idx_patches = idx_patches.astype(jnp.int32)

        if ndim_kernel == 1:
            select_all_tensors = select_all_tensors_1d
        elif ndim_kernel == 2:
            select_all_tensors = select_all_tensors_2d

        select_tensors = select_tensor if self.shared_weights else select_all_tensors

        out = vmap(select_tensors, (None, 0))(EPS_tensors, idx_patches)

        return out


class EPSFirstLayer(_EPSFirstLayer):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return False


class EPSSharedFirstLayer(_EPSFirstLayer):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True


class _EPSMiddleLayer(nn.Module):
    bond_dim_out: int
    filter_shape: Sequence[int]
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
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
    def __call__(self, inputs: Array):
        bond_dim_in = inputs.shape[-1]
        bond_dim_out = self.bond_dim_out

        if isinstance(self.filter_shape, int):
            raise TypeError("Expected Conv filter_shape to be a" " tuple/list of integers (eg.: [3, 3]) but got" f" {self.filter_shape}.")
        else:
            filter_shape = tuple(self.filter_shape)
        ndim_kernel = len(filter_shape)
        kernel_total_size = prod(filter_shape)

        # self.stride or (1,) * (inputs.ndim - 2)
        window_strides = maybe_broadcast(self.window_strides, self.filter_shape)
        lhs_dilation = maybe_broadcast(self.lhs_dilation, self.filter_shape)
        rhs_dilation = maybe_broadcast(self.rhs_dilation, self.filter_shape)

        padding_lax = canonicalize_padding(self.padding, len(filter_shape))
        if padding_lax == "CIRCULAR":
            filter_shape_dilated = [(k - 1) * d + 1 for k, d in zip(filter_shape, rhs_dilation)]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = zero_pad + [((k - 1) // 2, k // 2) for k in filter_shape_dilated] + [(0, 0)]
            inputs = jnp.pad(inputs, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(inputs.shape)
        # EPS_dim = bond_dim_in**kernel_total_size

        conv_output_shape = eval_shape(
            lambda lhs, rhs: lax.conv_general_dilated(
                lhs=lhs,
                rhs=rhs,
                window_strides=window_strides,
                padding=padding_lax,
                dimension_numbers=dimension_numbers,
                lhs_dilation=lhs_dilation,
                rhs_dilation=rhs_dilation,
            ),
            inputs,
            ShapedArray(filter_shape + (bond_dim_in, bond_dim_out), inputs.dtype),
        ).shape

        if self.shared_weights:
            # One shared EPS kernel for all spins in the output.
            # EPS_shape = (bond_dim_out, EPS_dim)
            EPS_shape = (bond_dim_out,) + tuple([bond_dim_in] * kernel_total_size)
            # EPS_shape =  tuple([bond_dim_in] * kernel_total_size) + (bond_dim_out,)
        else:
            # One (unshared) convolutional kernel per each pixel in the output.
            # EPS_shape = conv_output_shape[1:-1] + (bond_dim_out, EPS_dim)
            EPS_shape = conv_output_shape[1:-1] + (bond_dim_out,) + tuple([bond_dim_in] * kernel_total_size)
            # EPS_shape = conv_output_shape[1:-1] + tuple([bond_dim_in] * kernel_total_size) + (bond_dim_out,)

        # initializer = normal(stddev=1 / jnp.sqrt(EPS_dim))
        # EPS_tensors = self.param("EPS_middle", initializer, EPS_shape, self.param_dtype)
        iden_EPS = jnp.ones(EPS_shape, dtype=self.param_dtype)
        EPS_tensors = self.param("EPS_middle", self.kernel_init, EPS_shape, self.param_dtype) + iden_EPS

        patches = lax.conv_general_dilated_patches(
            inputs,
            filter_shape,
            window_strides,
            padding_lax,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
        )

        patches = patches.reshape(conv_output_shape[: (ndim_kernel + 1)] + (prod(filter_shape), bond_dim_in))

        if ndim_kernel == 1:
            contract_all_tensors = contract_all_tensors_1d
            contract_all_tensors_shared = contract_all_tensors_shared_1d
        elif ndim_kernel == 2:
            contract_all_tensors = contract_all_tensors_2d
            contract_all_tensors_shared = contract_all_tensors_shared_2d

        contract_tensors = contract_all_tensors_shared if self.shared_weights else contract_all_tensors

        out = vmap(contract_tensors, (None, 0))(EPS_tensors, patches)

        return out


class EPSMiddleLayer(_EPSMiddleLayer):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return False


class EPSSharedMiddleLayer(_EPSMiddleLayer):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True


class _EPSFinalLayer(nn.Module):
    filter_shape: Sequence[int]
    """EntanglePlaquettes size."""
    window_strides: Union[None, int, Sequence[int]] = 1
    """Stride of the EntanglePlaquettes."""
    padding: PaddingLike = "VALID"
    """Padding mode for the EntanglePlaquettes."""
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    """Input dilation rate for EntanglePlaquettes."""
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    """Kernel dilation rate for EntanglePlaquettes."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

    @nn.compact
    def __call__(self, inputs: Array):
        bond_dim_in = inputs.shape[-1]
        bond_dim_out = 1

        if isinstance(self.filter_shape, int):
            raise TypeError("Expected Conv filter_shape to be a" " tuple/list of integers (eg.: [3, 3]) but got" f" {self.filter_shape}.")
        else:
            filter_shape = tuple(self.filter_shape)
        ndim_kernel = len(filter_shape)
        kernel_total_size = prod(filter_shape)

        # self.stride or (1,) * (inputs.ndim - 2)
        window_strides = maybe_broadcast(self.window_strides, self.filter_shape)
        lhs_dilation = maybe_broadcast(self.lhs_dilation, self.filter_shape)
        rhs_dilation = maybe_broadcast(self.rhs_dilation, self.filter_shape)

        padding_lax = canonicalize_padding(self.padding, len(filter_shape))
        if padding_lax == "CIRCULAR":
            filter_shape_dilated = [(k - 1) * d + 1 for k, d in zip(filter_shape, rhs_dilation)]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = zero_pad + [((k - 1) // 2, k // 2) for k in filter_shape_dilated] + [(0, 0)]
            inputs = jnp.pad(inputs, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(inputs.shape)
        # EPS_dim = bond_dim_in**kernel_total_size

        conv_output_shape = eval_shape(
            lambda lhs, rhs: lax.conv_general_dilated(
                lhs=lhs,
                rhs=rhs,
                window_strides=window_strides,
                padding=padding_lax,
                dimension_numbers=dimension_numbers,
                lhs_dilation=lhs_dilation,
                rhs_dilation=rhs_dilation,
            ),
            inputs,
            ShapedArray(filter_shape + (bond_dim_in, bond_dim_out), inputs.dtype),
        ).shape

        if self.shared_weights:
            # One shared EPS kernel for all spins in the output.
            # EPS_shape = (EPS_dim,)
            EPS_shape = tuple([bond_dim_in] * kernel_total_size)
        else:
            # One (unshared) convolutional kernel per each pixel in the output.
            # EPS_shape = conv_output_shape[1:-1] + (EPS_dim,)
            EPS_shape = conv_output_shape[1:-1] + tuple([bond_dim_in] * kernel_total_size)

        # initializer = normal(stddev=1 / jnp.sqrt(EPS_dim))
        # EPS_tensors = self.param("EPS_final", initializer, EPS_shape, self.param_dtype)
        iden_EPS = jnp.ones(EPS_shape, dtype=self.param_dtype)
        EPS_tensors = self.param("EPS_final", self.kernel_init, EPS_shape, self.param_dtype) + iden_EPS

        patches = lax.conv_general_dilated_patches(
            inputs,
            filter_shape,
            window_strides,
            padding_lax,
            lhs_dilation,
            rhs_dilation,
            dimension_numbers,
        )

        patches = patches.reshape(conv_output_shape[: (ndim_kernel + 1)] + (prod(filter_shape), bond_dim_in))

        # print("EPS.shape=", EPS.shape)
        # print("patches.shape=", patches.shape)

        if ndim_kernel == 1:
            axis = -1
            contract_all_tensors = contract_all_tensors_1d
            contract_all_tensors_shared = contract_all_tensors_shared_1d
        elif ndim_kernel == 2:
            axis = (-1, -2)
            contract_all_tensors = contract_all_tensors_2d
            contract_all_tensors_shared = contract_all_tensors_shared_2d

        contract_tensors = contract_all_tensors_shared if self.shared_weights else contract_all_tensors

        ψs = vmap(contract_tensors, (None, 0))(EPS_tensors, patches)

        if self.log_mode:
            ψs = ψs.astype(dtype_complex(self.param_dtype))
            log_ψ = jnp.sum(jnp.log(ψs), axis=axis)
            return log_ψ
        else:
            ψ = jnp.prod(ψs, axis=axis)
            return ψ


class EPSFinalLayer(_EPSFinalLayer):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return False


class EPSSharedFinalLayer(_EPSFinalLayer):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True
