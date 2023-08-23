import jax.numpy as jnp

from deep_epdo import EPDOFirstLayer, EPDOSharedFirstLayer
from deep_sbdo import DiagMPSLayer

from typing import Sequence, Tuple, Union
from jax.nn.initializers import normal
from flax import linen as nn
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import DType, Array, NNInitFunc

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class deepEPpSBDO_example1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    kernel_size: Sequence[int] = (3,)
    strides: Sequence[int] = (1,)
    padding: PaddingLike = ("VALID",)
    input_dilation: Union[None, int, Sequence[int]] = (1,)
    kernel_dilation: Union[None, int, Sequence[int]] = (1,)
    bond_dim: int = 2
    kraus_dim: int = 2
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_epdo_first = EPDOSharedFirstLayer if self.shared else EPDOFirstLayer

        model_first1d = ma_class_epdo_first(
            self.hilbert,
            self.bond_dim,
            self.kraus_dim,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
            param_dtype=self.param_dtype,
        )

        model_final1d = DiagMPSLayer(
            self.bond_dim,
            self.kernel_init,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        x = model_first1d(x)
        x = model_final1d(x)
        return x
