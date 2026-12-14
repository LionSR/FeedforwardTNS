from collections.abc import Sequence
from math import isqrt, prod

import jax.numpy as jnp
from flax import linen as nn

# Need to know the spatial output shape of a standard convolution to
# create the unshared EntanglePlaquettes kernel.
from flax.linen.linear import _conv_dimension_numbers, canonicalize_padding
from jax import eval_shape, lax, vmap
from jax.core import ShapedArray
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex
from netket.utils.types import Array, DType, NNInitFunc

from .utils import maybe_broadcast


class _EPDO(nn.Module):
    """
    The base class of EPDO (Entangled Plaquette Density Operator) model
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    filter_shape: Sequence[int]
    """The size of the EntangledPlaquette kernel."""
    window_strides: Sequence[int] = 1
    """The stride of the EntangledPlaquettes."""
    padding: str | Sequence[tuple[int, int]] = "VALID"
    """The padding used in the EntangledPlaquette transformation."""
    lhs_dilation: Sequence[int] | None = None
    """The dilation applied to the input."""
    rhs_dilation: Sequence[int] | None = None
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

    @nn.compact
    def __call__(self, x: Array):
        N = self.hilbert.size
        d = self.hilbert.local_size
        Χ = self.kraus_dim

        bond_dim_in = 1
        bond_dim_out = 1

        if isinstance(self.filter_shape, int):
            raise TypeError(
                "Expected Conv filter_shape to be a"
                " tuple/list of integers (eg.: [3, 3]) but got"
                f" {self.filter_shape}."
            )
        filter_shape = tuple(self.filter_shape)
        ndim_kernel = len(filter_shape)

        # self.stride or (1,) * (inputs.ndim - 2)
        window_strides = maybe_broadcast(self.window_strides, self.filter_shape)
        lhs_dilation = maybe_broadcast(self.lhs_dilation, self.filter_shape)
        rhs_dilation = maybe_broadcast(self.rhs_dilation, self.filter_shape)

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        xr, xc = jnp.split(x, 2, axis=-1)

        qn_xr = self.hilbert.states_to_local_indices(xr)
        qn_xc = self.hilbert.states_to_local_indices(xc)

        qn_xr = jnp.asarray(qn_xr, dtype=jnp.int8)
        qn_xc = jnp.asarray(qn_xc, dtype=jnp.int8)

        if ndim_kernel == 1:
            qn_xr = jnp.expand_dims(qn_xr, axis=-1)
            qn_xc = jnp.expand_dims(qn_xc, axis=-1)
        elif ndim_kernel == 2:
            L = isqrt(N)  # currently only support square lattice
            qn_xr = qn_xr.reshape(x_shape[0], L, L, 1)
            qn_xc = qn_xc.reshape(x_shape[0], L, L, 1)

        padding_lax = canonicalize_padding(self.padding, len(filter_shape))
        if padding_lax == "CIRCULAR":
            filter_shape_dilated = [
                (k - 1) * d + 1 for k, d in zip(filter_shape, rhs_dilation)
            ]
            zero_pad: list[tuple[int, int]] = [(0, 0)]
            pads = (
                zero_pad
                + [((k - 1) // 2, k // 2) for k in filter_shape_dilated]
                + [(0, 0)]
            )
            qn_xr = jnp.pad(qn_xr, pads, mode="wrap")
            qn_xc = jnp.pad(qn_xc, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(qn_xr.shape)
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
                ),
                qn_xr,
                ShapedArray(filter_shape + (bond_dim_in, bond_dim_out), qn_xr.dtype),
            ).shape

            # One (unshared) convolutional kernel per each pixel in the output.
            EPDO_shape = conv_output_shape[1:-1] + (EPDO_dim, Χ)

        # initializer = normal(stddev=0.1 / jnp.sqrt(EPDO_dim * Χ))
        EPDO_tensors = self.param(
            "EPDO_tensors", self.kernel_init, EPDO_shape, self.param_dtype
        )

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

        selected_tensors_r = vmap(select_tensors, (None, 0))(
            EPDO_tensors, idx_patches_r
        )
        selected_tensors_c = vmap(select_tensors, (None, 0))(
            EPDO_tensors, idx_patches_c
        )

        ρs = jnp.einsum(
            einsum_pattern, selected_tensors_r, jnp.conj(selected_tensors_c)
        )

        if self.log_mode:
            ρs = ρs.astype(dtype_complex(self.param_dtype))
            return jnp.sum(jnp.log(ρs), axis=axis)
        return jnp.prod(ρs, axis=axis)

    def __str__(self):
        # Get a list of all the attributes of the object
        attributes = vars(self)
        # Filter out the special attributes
        attributes = [a for a in attributes if not a.startswith("__")]
        attributes = [a for a in attributes if not a.startswith("_")]
        # Generate the attribute string
        return (
            "EPDO(\n    # attributes\n"
            + "\n".join(
                [
                    f"    {attribute} = {getattr(self, attribute)}"
                    for attribute in attributes
                ]
            )
            + "\n)"
        )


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
