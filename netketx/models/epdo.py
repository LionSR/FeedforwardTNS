from typing import Union, Any
import jax.numpy as jnp
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import AbstractHilbert
from netket.jax import dtype_complex

import math

from jax import lax
from jax import eval_shape
from jax import ShapedArray

# Need to know the spatial output shape of a standard convolution to
# create the unshared convolution kernel.

from typing import Any, List, Optional, Sequence, Tuple, Union

from flax.linen.linear import canonicalize_padding, _conv_dimension_numbers
from math import prod

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class _EPDO(nn.Module):
    """
    The base class of EPDO (Entangled Plaquette Density Operator) model
    """
    
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    kernel_size: Sequence[int] = (3,)
    """The size of the entangled plaquette kernel."""
    strides: int = 1
    """The stride of the entangled plaquette."""
    padding: PaddingLike = "VALID"
    """The padding used in the entangled plaquette transformation."""
    input_dilation: Union[None, int, Sequence[int]] = 1
    """The dilation applied to the input."""
    kernel_dilation: Union[None, int, Sequence[int]] = 1
    """The dilation applied to the kernel."""
    kraus_dim: int = 2
    """The Kraus dimension of each entangled plaquette."""
    param_dtype: DType = jnp.complex128
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""

    @property
    def shared_weights(self) -> bool:
        """Defines whether weights are shared or not between different pixels.

        Returns:
          `True` to use shared weights in convolution (regular convolution).
          `False` to use different weights at different pixels, a.k.a.
          "locally connected layer", "unshared convolution", or "local convolution".

        """
        ...

    @nn.compact
    def __call__(self, x: Array):
        d = self.hilbert.local_size
        # D = self.kraus_dim
        Χ = self.kraus_dim

        if isinstance(self.kernel_size, int):
            raise TypeError(
                "Expected Conv kernel_size to be a"
                " tuple/list of integers (eg.: [3, 3]) but got"
                f" {self.kernel_size}."
            )
        else:
            kernel_size = tuple(self.kernel_size)

        def maybe_broadcast(
            x: Optional[Union[int, Sequence[int]]]
        ) -> (Tuple[int, ...]):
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

        xr_indices = self.hilbert.states_to_local_indices(xr)
        xc_indices = self.hilbert.states_to_local_indices(xc)
        if len(kernel_size) == 2:
            N = self.hilbert.size
            L = math.isqrt(N)  # currently only support square lattice
            xr_indices = xr_indices.reshape(x_shape[0], L, L)
            xc_indices = xc_indices.reshape(x_shape[0], L, L)

        xr_indices = jnp.expand_dims(xr_indices, axis=-1)
        xc_indices = jnp.expand_dims(xc_indices, axis=-1)

        xr_indices = jnp.asarray(xr_indices, dtype=jnp.float32)  # for gpu
        xc_indices = jnp.asarray(xc_indices, dtype=jnp.float32)  # for gpu

        # self.strides or (1,) * (inputs.ndim - 2)
        strides = maybe_broadcast(self.strides)
        input_dilation = maybe_broadcast(self.input_dilation)
        kernel_dilation = maybe_broadcast(self.kernel_dilation)

        padding_lax = canonicalize_padding(self.padding, len(kernel_size))
        if padding_lax == "CIRCULAR":
            kernel_size_dilated = [
                (k - 1) * d + 1 for k, d in zip(kernel_size, kernel_dilation)
            ]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = (
                zero_pad
                + [((k - 1) // 2, k // 2) for k in kernel_size_dilated]
                + [(0, 0)]
            )
            xr_indices = jnp.pad(xr_indices, pads, mode="wrap")
            xc_indices = jnp.pad(xc_indices, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(xr_indices.shape)
        in_features = jnp.shape(xr_indices)[-1]

        if self.shared_weights:
            # One shared EPS kernel for all spins in the output.
            EPS_shape = (d ** (prod(kernel_size)),)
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
                xr_indices,
                ShapedArray(kernel_size + (in_features, 1), xr_indices.dtype),
            ).shape

            # One (unshared) convolutional kernel per each pixel in the output.
            EPS_shape = conv_output_shape[1:-1] + (d ** (prod(kernel_size)), Χ)

        # initializer = normal(stddev=0.1 / jnp.sqrt(d ** (prod(kernel_size))*Χ))
        EPS = self.param("EPDO", self.kernel_init, EPS_shape, self.param_dtype)

        patches_r = lax.conv_general_dilated_patches(
            xr_indices,
            kernel_size,
            strides,
            padding_lax,
            input_dilation,
            kernel_dilation,
            dimension_numbers,
        )

        patches_c = lax.conv_general_dilated_patches(
            xc_indices,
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
            return tensor[index.astype(int), :]

        if self.shared_weights:
            # NOT SUPPORTED YET
            selected_tensors_r = vmap(select_tensor, (None, 0))(EPS, patches_r)
            selected_tensors_c = vmap(select_tensor, (None, 0))(EPS, patches_c)
        else:
            if len(kernel_size) == 1:
                def select_all_tensors_1d(all_tensors, indices):
                    return vmap(select_tensor)(all_tensors, indices)

                selected_tensors_r = vmap(select_all_tensors_1d, (None, 0))(
                    EPS, patches_r
                )
                selected_tensors_c = vmap(select_all_tensors_1d, (None, 0))(
                    EPS, patches_c
                )
                # print(selected_tensors_r.shape)
                # print(selected_tensors_c.shape)
                y = jnp.einsum(
                    "ijk,ijk->ij", selected_tensors_r, jnp.conj(selected_tensors_c)
                )
                y = y.astype(dtype_complex(self.param_dtype))
                logpsi = jnp.sum(jnp.log(y), axis=-1)
            elif len(kernel_size) == 2:
                def select_all_tensors_2d(all_tensors, indices):
                    return vmap(vmap(select_tensor, (0, 0)), (0, 0))(
                        all_tensors, indices
                    )

                selected_tensors_r = vmap(select_all_tensors_2d, in_axes=(None, 0))(EPS, patches_r)
                selected_tensors_c = vmap(select_all_tensors_2d, in_axes=(None, 0))(EPS, patches_c)
                
                y = jnp.einsum("ijkl,ijkl->ijk", selected_tensors_r, jnp.conj(selected_tensors_c))
                
                y = y.astype(dtype_complex(self.param_dtype))
                log_psi = jnp.sum(jnp.log(y), axis=(-1, -2))
        return log_psi

    def __str__(self):
        # Get a list of all the attributes of the object
        attributes = vars(self)
        # Filter out the special attributes
        attributes = [a for a in attributes if not a.startswith("__")]
        attributes = [a for a in attributes if not a.startswith("_")]
        # Generate the attribute string
        attribute_string = (
            "EPDO(\n    # attributes\n"
            + "\n".join(
                [
                    f"    {attribute} = {getattr(self, attribute)}"
                    for attribute in attributes
                ]
            )
            + "\n)"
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
        # return super().__str__() + " + shared: False"
        return super().__str__() + "\n+  shared: False"


class EPDO_shared(_EPDO):
    """Convolution Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True

    def __str__(self):
        return super().__str__() + " + shared: True"
