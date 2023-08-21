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
    features: int = 2
    kernel_size: Sequence[int] = (3,)
    strides: Sequence[int] = (1,)
    padding: PaddingLike = ("VALID",)
    input_dilation: Union[None, int, Sequence[int]] = (1,)
    kernel_dilation: Union[None, int, Sequence[int]] = (1,)
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        model_first1d = EPSFirstLayer(
            self.hilbert,
            self.features,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
        )

        # strides_middle = (2,)
        # kernel_dilation_middle = (1,)
        # model_middle1d = EPSMiddleLayer(self.hilbert, self.features, self.kernel_size, strides_middle, self.padding,
        #                   self.input_dilation, kernel_dilation_middle)

        strides_final = (2,)
        kernel_dilation_final = (1,)
        # strides_final = (1,)
        # kernel_dilation_final = (2,)

        model_final1d = EPSFinalLayer(
            self.hilbert, self.kernel_size, strides_final, self.padding, self.input_dilation, kernel_dilation_final, log_mode=self.log_mode
        )

        x = model_first1d(x)
        # x = model_middle1d(x)
        x = model_final1d(x)
        return x


class DeepEPS_example2d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    features: int = 2
    kernel_size: Sequence[int] = (3, 3)
    strides: Sequence[int] = (1, 1)
    padding: PaddingLike = ("VALID",)
    input_dilation: Union[None, int, Sequence[int]] = (1, 1)
    kernel_dilation: Union[None, int, Sequence[int]] = (1, 1)
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        model_first = EPSFirstLayer(
            self.hilbert,
            self.features,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
        )

        # strides_middle = (1, 1)
        # kernel_dilation_middle = (2, 2)
        # model_middle = EPSMiddleLayer(
        #     self.hilbert,
        #     self.features,
        #     self.kernel_size,
        #     strides_middle,
        #     self.padding,
        #     self.input_dilation,
        #     kernel_dilation_middle,
        # )

        strides_final = (2, 2)
        kernel_dilation_final = (1, 1)
        model_final = EPSFinalLayer(
            self.hilbert, self.kernel_size, strides_final, self.padding, self.input_dilation, kernel_dilation_final, log_mode=self.log_mode
        )

        x = model_first(x)
        # x = model_middle(x)
        x = model_final(x)
        return x


class DeepEPS_example_shared2d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    features: int = 2
    kernel_size: Sequence[int] = (3, 3)
    strides: Sequence[int] = (1, 1)
    padding: PaddingLike = ("VALID",)
    input_dilation: Union[None, int, Sequence[int]] = (1, 1)
    kernel_dilation: Union[None, int, Sequence[int]] = (1, 1)
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        model_first = EPSSharedFirstLayer(
            self.hilbert,
            self.features,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
        )

        # strides_middle = (1, 1)
        # kernel_dilation_middle = (2, 2)
        # model_middle = EPSSharedMiddleLayer(
        #     self.hilbert,
        #     self.features,
        #     self.kernel_size,
        #     strides_middle,
        #     self.padding,
        #     self.input_dilation,
        #     kernel_dilation_middle,
        # )

        strides_final = (2, 2)
        kernel_dilation_final = (1, 1)
        model_final = EPSSharedFinalLayer(
            self.hilbert, self.kernel_size, strides_final, self.padding, self.input_dilation, kernel_dilation_final, log_mode=self.log_mode
        )

        x = model_first(x)
        # x = model_middle(x)
        x = model_final(x)
        return x
