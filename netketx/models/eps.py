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


class _EPS(nn.Module):
    """
    The base class of EPS (Entangled Plaquette State) model
    """

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    features: int = 1
    kernel_size: Sequence[int] = (3,)
    """The size of the EntangledPlaquette kernel."""
    strides: Sequence[int] = (1,)
    """The stride of the EntangledPlaquettes."""
    padding: PaddingLike = "VALID"
    """The padding used in the EntangledPlaquette transformation."""
    input_dilation: Union[None, int, Sequence[int]] = 1
    """The dilation applied to the input."""
    kernel_dilation: Union[None, int, Sequence[int]] = 1
    """The dilation applied to the EntangledPlaquette kernel."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the parameters."""
    log_mode: bool = False
    """Whether to compute the log of the wavefunction."""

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
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.astype(jnp.int8)  # for gpu
        # qn_x = qn_x.astype(jnp.float32)  # for gpu

        # in_features = jnp.shape(x)[-1]
        in_features = 1

        if len(kernel_size) == 2:  # 2D
            N = self.hilbert.size
            L = isqrt(N)  # currently only support square lattice
            qn_x = qn_x.reshape(x_shape[0], L, L)

        inputs = jnp.expand_dims(qn_x, axis=-1)

        # self.strides or (1,) * (inputs.ndim - 2)
        strides = maybe_broadcast(self.strides)
        input_dilation = maybe_broadcast(self.input_dilation)
        kernel_dilation = maybe_broadcast(self.kernel_dilation)

        padding_lax = canonicalize_padding(self.padding, len(kernel_size))
        if padding_lax == "CIRCULAR":
            kernel_size_dilated = [(k - 1) * d + 1 for k, d in zip(kernel_size, kernel_dilation)]
            zero_pad: List[Tuple[int, int]] = [(0, 0)]
            pads = zero_pad + [((k - 1) // 2, k // 2) for k in kernel_size_dilated] + [(0, 0)]
            inputs = jnp.pad(inputs, pads, mode="wrap")
            padding_lax = "VALID"

        dimension_numbers = _conv_dimension_numbers(inputs.shape)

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
                inputs,
                ShapedArray(kernel_size + (in_features, self.features), inputs.dtype),
            ).shape

            # One (unshared) convolutional kernel per each pixel in the output.
            EPS_shape = conv_output_shape[1:-1] + (d ** (prod(kernel_size)),)

        # initializer = normal(stddev=1/jnp.sqrt(d**(prod(kernel_size))))
        # EPS = self.param("EPS", self.kernel_init, EPS_shape, self.param_dtype)
        iden_EPS = jnp.ones(EPS_shape)
        EPS = self.param("EPS", self.kernel_init, EPS_shape, self.param_dtype) + iden_EPS

        patches = lax.conv_general_dilated_patches(
            inputs,
            kernel_size,
            strides,
            padding_lax,
            input_dilation,
            kernel_dilation, 
            dimension_numbers,
        )

        d_powered = d ** jnp.arange(prod(kernel_size))[::-1]
        patches = patches.dot(d_powered)

        def select_tensor(tensor, index):
            return tensor[index]

        if self.shared_weights:
            if len(kernel_size) == 1:
                out = vmap(select_tensor, (None, 0))(EPS, patches)
                if self.log_mode:
                    out = out.astype(dtype_complex(self.param_dtype))
                    log_ψ = jnp.sum(jnp.log(out), axis=-1)
                    return log_ψ
                else:
                    ψ = jnp.prod(out, axis=-1)
                    return ψ
            elif len(kernel_size) == 2:
                out = vmap(select_tensor, (None, 0))(EPS, patches)
                if self.log_mode:
                    out = out.astype(dtype_complex(self.param_dtype))
                    log_ψ = jnp.sum(jnp.log(out), axis=(-1, -2))
                    return log_ψ
                else:
                    ψ = jnp.prod(out, axis=(-1, -2))
                    return ψ
        else:
            if len(kernel_size) == 1:

                def select_all_tensors_1d(all_tensors, indices):
                    return vmap(select_tensor)(all_tensors, indices)

                out = vmap(select_all_tensors_1d, (None, 0))(EPS, patches)
                if self.log_mode:
                    out = out.astype(dtype_complex(self.param_dtype))
                    log_ψ = jnp.sum(jnp.log(out), axis=-1)
                    return log_ψ
                else:
                    ψ = jnp.prod(out, axis=-1)
                    return ψ
            elif len(kernel_size) == 2:

                def select_all_tensors_2d(all_tensors, indices):
                    return vmap(vmap(select_tensor, (0, 0)), (0, 0))(all_tensors, indices)

                out = vmap(select_all_tensors_2d, (None, 0))(EPS, patches)
                if self.log_mode:
                    out = out.astype(dtype_complex(self.param_dtype))
                    log_ψ = jnp.sum(jnp.log(out), axis=(-1, -2))
                    return log_ψ
                else:
                    ψ = jnp.prod(out, axis=(-1, -2))
                    return ψ


class EPS(_EPS):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return False


class EPS_shared(_EPS):
    """EntanglePlaquette Module wrapping `lax.conv_general_dilated`."""

    @property
    def shared_weights(self) -> bool:
        return True
