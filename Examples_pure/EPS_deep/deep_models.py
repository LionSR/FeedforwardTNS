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
    kernel_size: Sequence[int]
    strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    input_dilation: Union[None, int, Sequence[int]] = 1
    kernel_dilation: Union[None, int, Sequence[int]] = 1
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_eps_first = EPSSharedFirstLayer if self.shared else EPSFirstLayer
        # ma_class_eps_middle = EPSSharedMiddleLayer if self.shared else EPSMiddleLayer
        ma_class_eps_final = EPSSharedFinalLayer if self.shared else EPSFinalLayer

        model_first = ma_class_eps_first(
            self.hilbert,
            self.bond_dim_out,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        # strides_middle = (2,)
        # kernel_dilation_middle = (1,)
        # model_middle = ma_class_eps_middle(self.hilbert, bond_dim_out, self.kernel_size, strides_middle, self.padding,
        #                   self.input_dilation, kernel_dilation_middle, kernel_init=self.kernel_init, param_dtype=self.param_dtype)

        strides_final = (2,)
        kernel_dilation_final = (1,)
        # strides_final = (1,)
        # kernel_dilation_final = (2,)

        model_final = ma_class_eps_final(
            self.hilbert,
            self.kernel_size,
            strides_final,
            self.padding,
            self.input_dilation,
            kernel_dilation_final,
            log_mode=self.log_mode,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        x = model_first(x)
        # x = model_middle(x)
        x = model_final(x)
        return x


class DeepEPS_example2d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    bond_dim_out: int = 2
    kernel_size: Sequence[int] = (3, 3)
    strides: Sequence[int] = (1, 1)
    padding: PaddingLike = "VALID"
    input_dilation: Union[None, int, Sequence[int]] = (1, 1)
    kernel_dilation: Union[None, int, Sequence[int]] = (1, 1)
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_eps_first = EPSSharedFirstLayer if self.shared else EPSFirstLayer
        # ma_class_eps_middle = EPSSharedMiddleLayer if self.shared else EPSMiddleLayer
        ma_class_eps_final = EPSSharedFinalLayer if self.shared else EPSFinalLayer

        model_first = ma_class_eps_first(
            self.hilbert,
            self.bond_dim_out,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
        )

        # strides_middle = (1, 1)
        # kernel_dilation_middle = (2, 2)
        # model_middle = ma_class_eps_middle(
        #     self.hilbert,
        #     self.bond_dim_out,
        #     self.kernel_size,
        #     strides_middle,
        #     self.padding,
        #     self.input_dilation,
        #     kernel_dilation_middle,
        # )

        strides_final = (2, 2)
        kernel_dilation_final = (1, 1)
        model_final = ma_class_eps_final(
            self.hilbert,
            self.kernel_size,
            strides_final,
            self.padding,
            self.input_dilation,
            kernel_dilation_final,
            log_mode=self.log_mode,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        x = model_first(x)
        # x = model_middle(x)
        x = model_final(x)
        return x
