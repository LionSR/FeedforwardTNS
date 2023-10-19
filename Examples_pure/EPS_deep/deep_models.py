from typing import Sequence, Tuple, Union

import jax.numpy as jnp

from jax.nn.initializers import normal
from flax import linen as nn
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import DType, Array, NNInitFunc

from netketx.models import EPSFirstLayer, EPSMiddleLayer, EPSFinalLayer
from netketx.models import EPSSharedFirstLayer, EPSSharedMiddleLayer, EPSSharedFinalLayer

# from deep_eps import EPSFirstLayer, EPSSharedFirstLayer
# from deep_eps import EPSMiddleLayer, EPSSharedMiddleLayer
# from deep_eps import EPSFinalLayer, EPSSharedFinalLayer

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class DeepEPS_example1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    bond_dim_out: int = 2
    filter_shape: Sequence[int] = (2,)
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_eps_first = EPSSharedFirstLayer if self.shared else EPSFirstLayer
        ma_class_eps_middle = EPSSharedMiddleLayer if self.shared else EPSMiddleLayer
        ma_class_eps_final = EPSSharedFinalLayer if self.shared else EPSFinalLayer

        model_first = ma_class_eps_first(
            self.hilbert,
            self.bond_dim_out,
            self.filter_shape,
            self.window_strides,
            self.padding,
            self.lhs_dilation,
            self.rhs_dilation,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        stride_middle = (2,)
        rhs_dilation_middle = (1,)
        model_middle = ma_class_eps_middle(
            self.bond_dim_out + 1,
            self.filter_shape,
            stride_middle,
            self.padding,
            self.lhs_dilation,
            rhs_dilation_middle,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        stride_final = (2,)
        rhs_dilation_final = (1,)
        stride_final = (1,)
        rhs_dilation_final = (2,)

        model_final = ma_class_eps_final(
            self.filter_shape,
            stride_final,
            self.padding,
            self.lhs_dilation,
            rhs_dilation_final,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        x = model_first(x)
        x = model_middle(x)
        x = model_final(x)
        return x


class DeepEPS_example2d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    bond_dim_out: int = 2
    filter_shape: Sequence[int] = (3, 3)
    window_strides: Sequence[int] = (1, 1)
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = (1, 1)
    rhs_dilation: Union[None, int, Sequence[int]] = (1, 1)
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_eps_first = EPSSharedFirstLayer if self.shared else EPSFirstLayer
        ma_class_eps_middle = EPSSharedMiddleLayer if self.shared else EPSMiddleLayer
        ma_class_eps_final = EPSSharedFinalLayer if self.shared else EPSFinalLayer

        model_first = ma_class_eps_first(
            self.hilbert,
            self.bond_dim_out,
            self.filter_shape,
            self.window_strides,
            self.padding,
            self.lhs_dilation,
            self.rhs_dilation,
        )

        stride_middle = (1, 1)
        rhs_dilation_middle = (2, 2)
        model_middle = ma_class_eps_middle(
            self.bond_dim_out + 1,
            self.filter_shape,
            stride_middle,
            self.padding,
            self.lhs_dilation,
            rhs_dilation_middle,
        )

        stride_final = (2, 2)
        rhs_dilation_final = (1, 1)
        model_final = ma_class_eps_final(
            self.filter_shape,
            stride_final,
            self.padding,
            self.lhs_dilation,
            rhs_dilation_final,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        x = model_first(x)
        x = model_middle(x)
        x = model_final(x)
        return x
