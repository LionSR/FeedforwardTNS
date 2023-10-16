from typing import List, Sequence, Tuple, Union
import jax.numpy as jnp
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex

from math import isqrt, prod

from jax import eval_shape
from jax.core import ShapedArray

# Need to know the spatial output shape of a standard convolution to
# create the unshared EntanglePlaquettes kernel.

from flax.linen.linear import canonicalize_padding, _conv_dimension_numbers

from .utils import maybe_broadcast

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class _EPDO(nn.Module):
    """
    The base class of EPDO (Entangled Plaquette Density Operator) model
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    filter_shape: Sequence[int]
    """The size of the EntangledPlaquette kernel."""
    window_strides: Union[None, int, Sequence[int]] = 1
    """The stride of the EntangledPlaquettes."""
    padding: PaddingLike = "VALID"
    """The padding used in the EntangledPlaquette transformation."""
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    """The dilation applied to the input."""
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    """The dilation applied to the kernel."""
    kraus_dim: int = 2
    """The Kraus dimension of each EntangledPlaquettes."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """whether to return the log of the density matrix."""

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
        Χ = self.kraus_dim

        bond_dim_in = 1
        bond_dim_out = 2

        if isinstance(self.filter_shape, int):
            raise TypeError("Expected Conv filter_shape to be a" " tuple/list of integers (eg.: [3, 3]) but got" f" {self.filter_shape}.")
        else:
            filter_shape = tuple(self.filter_shape)
        ndim_kernel = len(filter_shape)

        # self.stride or (1,) * (inputs.ndim - 2)
        window_strides = maybe_broadcast(self.window_strides, self.filter_shape)
        lhs_dilation = maybe_broadcast(self.lhs_dilation, self.filter_shape)
        rhs_dilation = maybe_broadcast(self.rhs_dilation, self.filter_shape)

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        x = x.reshape([-1, N, 2], order="F")

        qn_x = self.hilbert.states_to_local_indices(x)

        if ndim_kernel == 1:
            pass
        elif ndim_kernel == 2:
            L = isqrt(N)  # currently only support square lattice
            qn_x = qn_x.reshape(x_shape[0], L, L, 2)

        padding_lax = canonicalize_padding(self.padding, len(filter_shape))
        if padding_lax == "CIRCULAR":
            filter_shape_dilated = [(k - 1) * d + 1 for k, d in zip(filter_shape, rhs_dilation)]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = zero_pad + [((k - 1) // 2, k // 2) for k in filter_shape_dilated] + [(0, 0)]
            qn_x = jnp.pad(qn_x, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(qn_x.shape)
        kernel_total_size = prod(filter_shape)
        EPDO_dim = d**kernel_total_size

        if self.shared_weights:
            # One shared EPDO kernel for all spins in the output.
            EPDO_shape = (EPDO_dim, Χ)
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
                    feature_group_count=2,
                ),
                qn_x,
                ShapedArray(filter_shape + (bond_dim_in, bond_dim_out), qn_x.dtype),
            ).shape

            # One (unshared) convolutional kernel per each pixel in the output.
            EPDO_shape = conv_output_shape[1:-1] + (EPDO_dim, Χ)

        # initializer = normal(stddev=0.1 / jnp.sqrt(EPDO_dim * Χ))
        iden_EPDO = jnp.ones(EPDO_shape, dtype=self.param_dtype)
        EPDO_tensors = self.param("EPDO_tensors", self.kernel_init, EPDO_shape, self.param_dtype) + iden_EPDO

        kernel_shared_shape = filter_shape + (bond_dim_in, bond_dim_out)
        d_powered = d ** jnp.arange(kernel_total_size, dtype=jnp.int32)[::-1]
        # kernel_shared = d_powered.reshape(kernel_shared_shape)
        kernel_shared = jnp.tile(d_powered, 2).reshape(kernel_shared_shape, order="F")

        idx_patches = lax.conv_general_dilated(
            lhs=qn_x,
            rhs=kernel_shared,
            window_strides=window_strides,
            padding=padding_lax,
            lhs_dilation=lhs_dilation,
            rhs_dilation=rhs_dilation,
            dimension_numbers=dimension_numbers,
            feature_group_count=2,
            preferred_element_type=jnp.float32,
            # preferred_element_type=jnp.int32,
        )

        # idx_patches = jnp.squeeze(idx_patches, axis=-1)
        idx_patches = idx_patches.astype(jnp.int32)

        idx_patches_r = idx_patches[..., 0]
        idx_patches_c = idx_patches[..., 1]

        def select_tensor(tensor, index):
            return tensor[index, :]

        def select_all_tensors_1d(all_tensors, indices):
            return vmap(select_tensor)(all_tensors, indices)

        def select_all_tensors_2d(all_tensors, indices):
            return vmap(vmap(select_tensor))(all_tensors, indices)

        if ndim_kernel == 1:
            select_all_tensors = select_all_tensors_1d
            axis = -1
            einsum_pattern = "ijk,ijk->ij"
        elif ndim_kernel == 2:
            select_all_tensors = select_all_tensors_2d
            axis = (-1, -2)
            einsum_pattern = "ijkl,ijkl->ijk"

        select_tensors = select_tensor if self.shared_weights else select_all_tensors

        selected_tensors_r = vmap(select_tensors, (None, 0))(EPDO_tensors, idx_patches_r)
        selected_tensors_c = vmap(select_tensors, (None, 0))(EPDO_tensors, idx_patches_c)

        ρs = jnp.einsum(einsum_pattern, selected_tensors_r, jnp.conj(selected_tensors_c))

        if self.log_mode:
            ρs = ρs.astype(dtype_complex(self.param_dtype))
            log_ρ = jnp.sum(jnp.log(ρs), axis=axis)
            return log_ρ
        else:
            ρ = jnp.prod(ρs, axis=axis)
            return ρ

    def __str__(self):
        # Get a list of all the attributes of the object
        attributes = vars(self)
        # Filter out the special attributes
        attributes = [a for a in attributes if not a.startswith("__")]
        attributes = [a for a in attributes if not a.startswith("_")]
        # Generate the attribute string
        attribute_string = (
            "EPDO(\n    # attributes\n" + "\n".join([f"    {attribute} = {getattr(self, attribute)}" for attribute in attributes]) + "\n)"
        )
        return attribute_string


class EPDO(_EPDO):
    """
    Entangled Plaquette Density Operator (EPDO) class.

    This class implements a quantum mixed state ansatz based on the entangled plaquette
    density operator. The EPDO is a generalization of the entangled pair density
    operator (EPDO) and is designed for two-dimensional lattice systems.

    In this implementation, the weights of the EPDO are not shared between different
    pixels, allowing for a more expressive ansatz.
    """

    @property
    def shared_weights(self) -> bool:
        return False

    def __str__(self):
        return super().__str__() + "\n+  shared: False"


class EPDO_shared(_EPDO):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True

    def __str__(self):
        return super().__str__() + " + shared: True"
