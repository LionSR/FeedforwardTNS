from typing import Union, List, Optional, Sequence, Tuple
import jax.numpy as jnp
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import HomogeneousHilbert
from netket.jax import dtype_complex

from math import isqrt

from jax import eval_shape
from jax.core import ShapedArray

# Need to know the spatial output shape of a standard convolution to
# create the unshared EntanglePlaquettes kernel.

from flax.linen.linear import canonicalize_padding, _conv_dimension_numbers
from math import prod

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class _EPDO(nn.Module):
    """
    The base class of EPDO (Entangled Plaquette Density Operator) model
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    kernel_size: Sequence[int]
    """The size of the EntangledPlaquette kernel."""
    strides: Union[None, int, Sequence[int]] = 1
    """The stride of the EntangledPlaquettes."""
    padding: PaddingLike = "VALID"
    """The padding used in the EntangledPlaquette transformation."""
    input_dilation: Union[None, int, Sequence[int]] = 1
    """The dilation applied to the input."""
    kernel_dilation: Union[None, int, Sequence[int]] = 1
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
        d = self.hilbert.local_size
        # D = self.kraus_dim
        Χ = self.kraus_dim

        bond_dim_in = 1
        bond_dim_out = 1

        if isinstance(self.kernel_size, int):
            raise TypeError("Expected Conv kernel_size to be a" " tuple/list of integers (eg.: [3, 3]) but got" f" {self.kernel_size}.")
        else:
            kernel_size = tuple(self.kernel_size)

        def maybe_broadcast(x: Optional[Union[int, Sequence[int]]]) -> Tuple[int, ...]:
            if x is None:
                # backward compatibility with using None as sentinel for
                # broadcast 1
                x = 1
            if isinstance(x, int):
                return (x,) * len(kernel_size)
            return tuple(x)

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        xr, xc = jnp.split(x, 2, axis=-1)

        qn_xr = self.hilbert.states_to_local_indices(xr)
        qn_xc = self.hilbert.states_to_local_indices(xc)
        if len(kernel_size) == 2:
            N = self.hilbert.size
            L = isqrt(N)  # currently only support square lattice
            qn_xr = qn_xr.reshape(x_shape[0], L, L)
            qn_xc = qn_xc.reshape(x_shape[0], L, L)

        qn_xr = jnp.asarray(qn_xr, dtype=jnp.int8)
        qn_xc = jnp.asarray(qn_xc, dtype=jnp.int8)

        qn_xr = jnp.expand_dims(qn_xr, axis=-1)
        qn_xc = jnp.expand_dims(qn_xc, axis=-1)

        # self.strides or (1,) * (inputs.ndim - 2)
        strides = maybe_broadcast(self.strides)
        input_dilation = maybe_broadcast(self.input_dilation)
        kernel_dilation = maybe_broadcast(self.kernel_dilation)

        padding_lax = canonicalize_padding(self.padding, len(kernel_size))
        if padding_lax == "CIRCULAR":
            kernel_size_dilated = [(k - 1) * d + 1 for k, d in zip(kernel_size, kernel_dilation)]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = zero_pad + [((k - 1) // 2, k // 2) for k in kernel_size_dilated] + [(0, 0)]
            qn_xr = jnp.pad(qn_xr, pads, mode="wrap")
            qn_xc = jnp.pad(qn_xc, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(qn_xr.shape)
        bond_dim_in = jnp.shape(qn_xr)[-1]

        if self.shared_weights:
            # One shared EPDO kernel for all spins in the output.
            EPDOshape = (d ** (prod(kernel_size)), Χ)
        else:
            conv_output_shape = eval_shape(
                lambda lhs, rhs: lax.conv_general_dilated(
                    lhs=lhs,
                    rhs=rhs,
                    window_strides=strides,
                    padding=padding_lax,
                    dimension_numbers=dimension_numbers,
                    lhs_dilation=input_dilation,
                    rhs_dilation=kernel_dilation,
                ),
                qn_xr,
                ShapedArray(kernel_size + (bond_dim_in, bond_dim_out), qn_xr.dtype),
            ).shape

            # One (unshared) convolutional kernel per each pixel in the output.
            EPDOshape = conv_output_shape[1:-1] + (d ** (prod(kernel_size)), Χ)

        # initializer = normal(stddev=0.1 / jnp.sqrt(d ** (prod(kernel_size))*Χ))
        EPDO = self.param("EPDO", self.kernel_init, EPDOshape, self.param_dtype)

        patches_r = lax.conv_general_dilated_patches(
            qn_xr,
            kernel_size,
            strides,
            padding_lax,
            input_dilation,
            kernel_dilation,
            dimension_numbers,
        )

        patches_c = lax.conv_general_dilated_patches(
            qn_xc,
            kernel_size,
            strides,
            padding_lax,
            input_dilation,
            kernel_dilation,
            dimension_numbers,
        )

        d_powered = d ** jnp.arange(prod(kernel_size))[::-1]
        patches_r = patches_r.dot(d_powered)
        patches_c = patches_c.dot(d_powered)

        def select_tensor(tensor, index):
            return tensor[index, :]

        if self.shared_weights:
            selected_tensors_r = vmap(select_tensor, (None, 0))(EPDO, patches_r)
            selected_tensors_c = vmap(select_tensor, (None, 0))(EPDO, patches_c)
            # print(selected_tensors_r.shape)
            # print(selected_tensors_c.shape)
            if len(kernel_size) == 1:
                out = jnp.einsum("ijk,ijk->ij", selected_tensors_r, jnp.conj(selected_tensors_c))
                if self.log_mode:
                    out = out.astype(dtype_complex(self.param_dtype))
                    log_ρ = jnp.sum(jnp.log(out), axis=-1)
                    return log_ρ
                else:
                    ρ = jnp.prod(out, axis=-1)
                    return ρ
            elif len(kernel_size) == 2:
                out = jnp.einsum("ijkl,ijkl->ijk", selected_tensors_r, jnp.conj(selected_tensors_c))
                if self.log_mode:
                    out = out.astype(dtype_complex(self.param_dtype))
                    log_ρ = jnp.sum(jnp.log(out), axis=(-1, -2))
                    return log_ρ
                else:
                    ρ = jnp.prod(out, axis=(-1, -2))
                    return ρ
        else:
            if len(kernel_size) == 1:

                def select_all_tensors_1d(all_tensors, indices):
                    return vmap(select_tensor)(all_tensors, indices)

                selected_tensors_r = vmap(select_all_tensors_1d, (None, 0))(EPDO, patches_r)
                selected_tensors_c = vmap(select_all_tensors_1d, (None, 0))(EPDO, patches_c)
                # print(selected_tensors_r.shape)
                # print(selected_tensors_c.shape)
                out = jnp.einsum("ijk,ijk->ij", selected_tensors_r, jnp.conj(selected_tensors_c))
                if self.log_mode:
                    out = out.astype(dtype_complex(self.param_dtype))
                    log_ρ = jnp.sum(jnp.log(out), axis=-1)
                    return log_ρ
                else:
                    ρ = jnp.prod(out, axis=-1)
                    return ρ

            elif len(kernel_size) == 2:

                def select_all_tensors_2d(all_tensors, indices):
                    return vmap(vmap(select_tensor, (0, 0)), (0, 0))(all_tensors, indices)

                selected_tensors_r = vmap(select_all_tensors_2d, in_axes=(None, 0))(EPDO, patches_r)
                selected_tensors_c = vmap(select_all_tensors_2d, in_axes=(None, 0))(EPDO, patches_c)

                out = jnp.einsum("ijkl,ijkl->ijk", selected_tensors_r, jnp.conj(selected_tensors_c))
                if self.log_mode:
                    out = out.astype(dtype_complex(self.param_dtype))
                    log_ρ = jnp.sum(jnp.log(out), axis=(-1, -2))
                    return log_ρ
                else:
                    ρ = jnp.prod(out, axis=(-1, -2))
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
