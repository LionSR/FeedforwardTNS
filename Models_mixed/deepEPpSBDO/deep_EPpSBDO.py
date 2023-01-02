from typing import Union, Any
import jax.numpy as jnp
import jax
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import AbstractHilbert

import math

import flax
from jax import lax

from jax import eval_shape
from jax import lax
from jax import ShapedArray

from jax import eval_shape

# Need to know the spatial output shape of a standard convolution to
# create the unshared convolution kernel.

from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, Union

from flax.linen.linear import canonicalize_padding, _conv_dimension_numbers
from math import prod

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


from typing import Union, Any
import jax.numpy as jnp
import jax
from jax import lax
from jax import vmap
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import AbstractHilbert

import math

import flax
from jax import lax

from jax import eval_shape
from jax import lax
from jax import ShapedArray

from jax import eval_shape

# Need to know the spatial output shape of a standard convolution to
# create the unshared convolution kernel.

from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, Union

from flax.linen.linear import canonicalize_padding, _conv_dimension_numbers
from math import prod

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class _EPDOFirstLayer(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int = 2
    kraus_dim: int = 2
    kernel_size: Sequence[int] = (3,)
    strides: Sequence[int] = (1,)
    padding: PaddingLike = "VALID"
    input_dilation: Union[None, int, Sequence[int]] = 1
    kernel_dilation: Union[None, int, Sequence[int]] = 1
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
        D = self.bond_dim
        Χ = self.kraus_dim

        in_features = 1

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
                return (x,) * len(self.kernel_size)
            return tuple(x)

        # self.strides or (1,) * (inputs.ndim - 2)
        strides = maybe_broadcast(self.strides)
        input_dilation = maybe_broadcast(self.input_dilation)
        kernel_dilation = maybe_broadcast(self.kernel_dilation)

        kernel_total = prod(kernel_size)
        EPDO_features = d**kernel_total

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        xr, xc = jnp.split(x, 2, axis=-1)

        xr_indices = self.hilbert.states_to_local_indices(xr)
        xc_indices = self.hilbert.states_to_local_indices(xc)

        xr_indices = jnp.asarray(xr_indices, dtype=jnp.float32)  # for gpu
        xc_indices = jnp.asarray(xc_indices, dtype=jnp.float32)  # for gpu
        if len(kernel_size) == 2:  # 2D
            N = self.hilbert.size
            L = math.isqrt(N)  # currently only support square lattice
            xr_indices = xr_indices.reshape(x_shape[0], L, L)
            xc_indices = xc_indices.reshape(x_shape[0], L, L)

        xr_indices = jnp.expand_dims(xr_indices, axis=-1)
        xc_indices = jnp.expand_dims(xc_indices, axis=-1)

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
            ShapedArray(kernel_size + (in_features, D), xr_indices.dtype),
        ).shape

        if self.shared_weights:
            # One shared EPDO kernel for all spins in the output.
            EPDO_shape = (EPDO_features, Χ, D)
        else:
            # One (unshared) convolutional kernel per each pixel in the output.
            EPDO_shape = conv_output_shape[1:-1] + (EPDO_features, Χ, D)

        # initializer = normal(stddev=1/jnp.sqrt(d**(prod(kernel_size))))
        # initializer = normal(stddev=1 / jnp.sqrt(EPDO_features))
        # initializer = kernel_init(stddev=1/jnp.sqrt(EPDO_features))
        EPDO = self.param("EPDO_first", self.kernel_init, EPDO_shape, self.param_dtype)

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

        if self.shared_weights:
            selected_tensors_r = vmap(select_tensor, (None, 0))(EPDO, patches_r)
            selected_tensors_c = vmap(select_tensor, (None, 0))(EPDO, patches_c)
            out = jnp.einsum(
                "ijkm,ijkn->ijmn", selected_tensors_r, jnp.conj(selected_tensors_c)
            )
        else:
            if len(kernel_size) == 1:
                selected_tensors_r = vmap(select_all_tensors_1d, (None, 0))(
                    EPDO, patches_r
                )
                selected_tensors_c = vmap(select_all_tensors_1d, (None, 0))(
                    EPDO, patches_c
                )
                out = jnp.einsum(
                    "ijkm,ijkn->ijmn", selected_tensors_r, jnp.conj(selected_tensors_c)
                )
            elif len(kernel_size) == 2:
                selected_tensors_r = vmap(select_all_tensors_2d, (None, 0))(
                    EPDO, patches_r
                )
                selected_tensors_c = vmap(select_all_tensors_2d, (None, 0))(
                    EPDO, patches_c
                )
                out = jnp.einsum(
                    "ipqkm,ipqkn->ipqmn",
                    selected_tensors_r,
                    jnp.conj(selected_tensors_c),
                )
        return out


class EPDOFirstLayer(_EPDOFirstLayer):
    """Convolution Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return False


class EPDOSharedFirstLayer(_EPDOFirstLayer):
    """Convolution Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True


@jax.jit
def select_tensor(tensor, index):
    return tensor[index.astype(int), :, :]


@jax.jit
def select_all_tensors_1d(all_tensors, indices):
    return vmap(select_tensor)(all_tensors, indices)


@jax.jit
def select_all_tensors_2d(all_tensors, indices):
    return vmap(vmap(select_tensor, (0, 0)), (0, 0))(all_tensors, indices)


class EPDOFirstLayer(_EPDOFirstLayer):
    """Convolution Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return False


class EPDOFirstLayer_shared(_EPDOFirstLayer):
    """Convolution Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True


class MPSDiagLayer(nn.Module):
    # num_strings: int = 2
    """The number of strings"""
    bond_dim: int = 3
    """Virtual dimension of the MPS tensors."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """the initializer for the MPS weights."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPS are real or complex."""

    @nn.compact
    def __call__(self, x):
        x_shape = x.shape
        L = x_shape[-3]
        d = x_shape[-1]
        D = self.bond_dim

        # MPSDiag_tensors_shape = (self.num_strings, L, d, D)
        MPSDiag_tensors_shape = (L, d, D)
        # MPSDiag_tensors =  self.param("tensor", self.kernel_init, MPSDiag_tensors_shape, self.param_dtype)
        iden_tensors = jnp.ones(MPSDiag_tensors_shape, dtype=self.param_dtype)
        MPSDiag_tensors = (
            self.param(
                "tensor", self.kernel_init, MPSDiag_tensors_shape, self.param_dtype
            )
            + iden_tensors
        )

        out = jnp.einsum(
            "ijkl,jkm,jln->ijmn", x, MPSDiag_tensors, jnp.conj(MPSDiag_tensors)
        )
        out1 = jnp.prod(out, axis=-3)
        log_ρ = jnp.log(jnp.sum(out1, axis=(-1, -2)))
        return log_ρ
