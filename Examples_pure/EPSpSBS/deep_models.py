from netketx.models import EPSFirstLayer, EPSSharedFirstLayer
from netketx.models import EPSMiddleLayer, EPSSharedMiddleLayer
from netketx.models import EPSFinalLayer, EPSSharedFinalLayer

# from deep_eps import EPSFirstLayer, EPSSharedFirstLayer
# from deep_eps import EPSMiddleLayer, EPSSharedMiddleLayer
# from deep_eps import EPSFinalLayer, EPSSharedFinalLayer

from deep_sbs import MPSLayer, DiagMPSLayer, DiagSBSLayer

from typing import Sequence, Tuple, Union
from jax.nn.initializers import normal

import jax.numpy as jnp

from flax import linen as nn
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import DType, Array, NNInitFunc

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class EPSpSBS_example1d(nn.Module):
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
            param_dtype=self.param_dtype,
        )

        num_strs = 4
        bond_dim = 2
        model_final1d = DiagSBSLayer(num_strs, bond_dim, param_dtype=self.param_dtype, log_mode=False)

        x = model_first1d(x)
        x = model_final1d(x)
        return x


class EPSpSBS_example2d(nn.Module):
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

        num_strs = 2
        bond_dim = 2
        model_final = DiagSBSLayer(num_strs, bond_dim, param_dtype=self.param_dtype, log_mode=False)

        x_shape = x.shape
        x = model_first(x)
        x = x.reshape(x_shape[0], -1, bond_dim)
        # print(x.shape)
        x = model_final(x)
        return x
