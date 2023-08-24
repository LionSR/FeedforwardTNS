from typing import Union, List, Optional, Sequence, Tuple
import jax.numpy as jnp
import jax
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
# create the unshared EntanglePlaquettes.

from flax.linen.linear import canonicalize_padding, _conv_dimension_numbers
from math import prod

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class _EPSFirstLayer(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim_out: int
    """Number of output features."""
    kernel_size: Sequence[int]
    """Size of the EntanglePlaquette kernel."""
    strides: Union[None, int, Sequence[int]] = 1
    """Stride of the EntanglePlaquettes."""
    padding: PaddingLike = "VALID"
    """Padding mode for the EntanglePlaquettes."""
    input_dilation: Union[None, int, Sequence[int]] = 1
    """Dilation rate for input of the EntanglePlaquettes."""
    kernel_dilation: Union[None, int, Sequence[int]] = 1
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
        d = self.hilbert.local_size
        bond_dim_in = 1
        bond_dim_out = self.bond_dim_out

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

        # self.strides or (1,) * (inputs.ndim - 2)
        strides = maybe_broadcast(self.strides)
        input_dilation = maybe_broadcast(self.input_dilation)
        kernel_dilation = maybe_broadcast(self.kernel_dilation)

        kernel_total_size = prod(kernel_size)
        EPS_dim = d**kernel_total_size

        x_shape = x.shape
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = jnp.asarray(qn_x, dtype=jnp.int8)

        if len(kernel_size) == 2:  # 2D
            N = self.hilbert.size
            L = isqrt(N)  # currently only support square lattice
            qn_x = qn_x.reshape(x_shape[0], L, L)

        inputs = jnp.expand_dims(qn_x, axis=-1)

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
            EPS_shape = (EPS_dim, bond_dim_out)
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
                ShapedArray(kernel_size + (bond_dim_in, bond_dim_out), inputs.dtype),
            ).shape

            # One (unshared) EntanglePlaquette kernel per each pixel in the output.
            EPS_shape = conv_output_shape[1:-1] + (EPS_dim, bond_dim_out)

        # initializer = normal(stddev=1/jnp.sqrt(d**(prod(kernel_size))))
        initializer = normal(stddev=1 / jnp.sqrt(EPS_dim))
        # initializer = kernel_init(stddev=1/jnp.sqrt(EPS_dim))

        # EPS_tensors = self.param("EPS_first", initializer, EPS_shape, self.param_dtype)
        iden_EPS = jnp.ones(EPS_shape)
        EPS_tensors = self.param("EPS_first", initializer, EPS_shape, self.param_dtype) + iden_EPS

        patches = lax.conv_general_dilated_patches(
            inputs,
            kernel_size,
            strides,
            padding_lax,
            input_dilation,
            kernel_dilation,
            dimension_numbers,
        )

        d_powered = d ** jnp.arange(kernel_total_size)[::-1]
        idx_patches = patches.dot(d_powered)

        if self.shared_weights:
            out = vmap(select_tensor, (None, 0))(EPS_tensors, idx_patches)
        else:
            if len(kernel_size) == 1:
                out = vmap(select_all_tensors_1d, (None, 0))(EPS_tensors, idx_patches)
            elif len(kernel_size) == 2:
                out = vmap(select_all_tensors_2d, (None, 0))(EPS_tensors, idx_patches)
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


@jax.jit
def select_tensor(tensor, index):
    return tensor[index, :]


@jax.jit
def select_all_tensors_1d(all_tensors, indices):
    return vmap(select_tensor)(all_tensors, indices)


@jax.jit
def select_all_tensors_2d(all_tensors, indices):
    return vmap(vmap(select_tensor, (0, 0)), (0, 0))(all_tensors, indices)


class _EPSMiddleLayer(nn.Module):
    hilbert: HomogeneousHilbert
    """Defines the Hilbert space."""
    bond_dim_out: int
    """Number of output features."""
    kernel_size: Sequence[int]
    """Size of the EntanglePlaquette kernel."""
    strides: Union[None, int, Sequence[int]] = 1
    """Stride of the EntanglePlaquettes."""
    padding: PaddingLike = "VALID"
    """Padding mode for the EntanglePlaquettes."""
    input_dilation: Union[None, int, Sequence[int]] = 1
    """Dilation rate for input of the EntanglePlaquettes."""
    kernel_dilation: Union[None, int, Sequence[int]] = 1
    """Dilation rate for kernel of the EntanglePlaquettes."""
    param_dtype: DType = jnp.float64
    """Data type of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the EntanglePlaquettes."""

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

        if isinstance(self.kernel_size, int):
            raise TypeError("Expected Conv kernel_size to be a" " tuple/list of integers (eg.: [3, 3]) but got" f" {self.kernel_size}.")
        else:
            kernel_size = tuple(self.kernel_size)

        # self.strides or (1,) * (inputs.ndim - 2)

        def maybe_broadcast(x: Optional[Union[int, Sequence[int]]]) -> Tuple[int, ...]:
            if x is None:
                # backward compatibility with using None as sentinel for
                # broadcast 1
                x = 1
            if isinstance(x, int):
                return (x,) * len(kernel_size)  # BUG
            return tuple(x)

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
        kernel_total_size = prod(kernel_size)
        EPS_dim = bond_dim_in**kernel_total_size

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
            ShapedArray(kernel_size + (bond_dim_in, bond_dim_out), inputs.dtype),
        ).shape

        if self.shared_weights:
            # One shared EPS kernel for all spins in the output.
            EPS_shape = (bond_dim_out, EPS_dim)
        else:
            # One (unshared) EntanglePlaquette kernel per each pixel in the output.
            EPS_shape = conv_output_shape[1:-1] + (self.bond_dim_out, EPS_dim)

        initializer = normal(stddev=1 / jnp.sqrt(EPS_dim))
        # initializer = kernel_init(stddev=1/jnp.sqrt(EPS_dim))
        EPS_tensors = self.param("EPS_middle", initializer, EPS_shape, self.param_dtype)

        patches = lax.conv_general_dilated_patches(
            inputs,
            kernel_size,
            strides,
            padding_lax,
            input_dilation,
            kernel_dilation,
            dimension_numbers,
        )
        if len(kernel_size) == 1:
            patches = patches.reshape(conv_output_shape[:2] + (prod(kernel_size), bond_dim_out))
        elif len(kernel_size) == 2:
            patches = patches.reshape(conv_output_shape[:3] + (prod(kernel_size), bond_dim_out))
        # print("EPS.shape=", EPS.shape)
        # print("patches.shape=", patches.shape)

        if self.shared_weights:
            if len(kernel_size) == 1:
                out = vmap(contract_all_tensors_shared_1d, (None, 0))(EPS_tensors, patches)
            elif len(kernel_size) == 2:
                out = vmap(contract_all_tensors_shared_2d, (None, 0))(EPS_tensors, patches)
        else:
            if len(kernel_size) == 1:
                out = vmap(contract_all_tensors_1d, (None, 0))(EPS_tensors, patches)
            elif len(kernel_size) == 2:
                out = vmap(contract_all_tensors_2d, (None, 0))(EPS_tensors, patches)

        return out


@jax.jit
def multi_kron(*vecs):
    result = 1
    for i, vec in enumerate(vecs[::-1]):
        result = result * jnp.expand_dims(vec, range(1, 1 + i))
    return result.ravel()


@jax.jit
def contract_tensor(tensor, vec):
    kron_vecs = multi_kron(*vec)
    return tensor.dot(kron_vecs)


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
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    kernel_size: Sequence[int]
    """EntanglePlaquettes size."""
    strides: Union[None, int, Sequence[int]] = 1
    """Stride of the EntanglePlaquettes."""
    padding: PaddingLike = "VALID"
    """Padding mode for the EntanglePlaquettes."""
    input_dilation: Union[None, int, Sequence[int]] = 1
    """Input dilation rate for EntanglePlaquettes."""
    kernel_dilation: Union[None, int, Sequence[int]] = 1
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
                return (x,) * len(kernel_size)  # BUG
            return tuple(x)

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
        kernel_total_size = prod(kernel_size)
        EPS_dim = bond_dim_in**kernel_total_size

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
            ShapedArray(kernel_size + (bond_dim_in, bond_dim_out), inputs.dtype),
        ).shape

        if self.shared_weights:
            # One shared EPS kernel for all spins in the output.
            EPS_shape = (EPS_dim,)
        else:
            # One (unshared) EntanglePlaquette kernel per each pixel in the output.
            EPS_shape = conv_output_shape[1:-1] + (EPS_dim,)

        initializer = normal(stddev=1 / jnp.sqrt(EPS_dim))
        # initializer = kernel_init(stddev=1/jnp.sqrt(EPS_dim))

        # EPS_tensors = self.param("EPS_final", initializer, EPS_shape, self.param_dtype)
        iden_EPS = jnp.ones(EPS_shape)
        EPS_tensors = self.param("EPS_final", initializer, EPS_shape, self.param_dtype) + iden_EPS

        patches = lax.conv_general_dilated_patches(
            inputs,
            kernel_size,
            strides,
            padding_lax,
            input_dilation,
            kernel_dilation,
            dimension_numbers,
        )
        if len(kernel_size) == 1:
            patches = patches.reshape(conv_output_shape[:2] + (prod(kernel_size), bond_dim_in))
        elif len(kernel_size) == 2:
            patches = patches.reshape(conv_output_shape[:3] + (prod(kernel_size), bond_dim_in))

        # print("EPS.shape=", EPS.shape)
        # print("patches.shape=", patches.shape)

        if self.shared_weights:
            if len(kernel_size) == 1:
                ψs = vmap(contract_all_tensors_shared_1d, (None, 0))(EPS_tensors, patches)
                if self.log_mode:
                    ψs = ψs.astype(dtype_complex(self.param_dtype))
                    log_ψ = jnp.sum(jnp.log(ψs), axis=-1)
                    return log_ψ
                else:
                    ψ = jnp.prod(ψs, axis=-1)
                    return ψ
            elif len(kernel_size) == 2:
                ψs = vmap(contract_all_tensors_shared_2d, (None, 0))(EPS_tensors, patches)
                if self.log_mode:
                    ψs = ψs.astype(dtype_complex(self.param_dtype))
                    log_ψ = jnp.sum(jnp.log(ψs), axis=(-1, -2))
                    return log_ψ
                else:
                    ψ = jnp.prod(ψs, axis=(-1, -2))
                    return ψ

        else:
            if len(kernel_size) == 1:
                ψs = vmap(contract_all_tensors_1d, (None, 0))(EPS_tensors, patches)
                if self.log_mode:
                    ψs = ψs.astype(dtype_complex(self.param_dtype))
                    log_ψ = jnp.sum(jnp.log(ψs), axis=-1)
                    return log_ψ
                else:
                    ψ = jnp.prod(ψs, axis=-1)
                    return ψ
            elif len(kernel_size) == 2:
                ψs = vmap(contract_all_tensors_2d, (None, 0))(EPS_tensors, patches)
                if self.log_mode:
                    ψs = ψs.astype(dtype_complex(self.param_dtype))
                    log_ψ = jnp.sum(jnp.log(ψs), axis=(-1, -2))
                    return log_ψ
                else:
                    ψ = jnp.prod(ψs, axis=(-1, -2))
                    return ψ

        return log_ψ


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
