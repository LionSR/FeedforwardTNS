import jax.numpy as jnp

from netketx.models import EPSFirstLayer, EPSSharedFirstLayer
from netketx.models import EPSMiddleLayer, EPSSharedMiddleLayer

from deep_mps import MPSPeriodicLayer, DiagMPSLayer

from typing import Sequence, Tuple, Union
from jax.nn.initializers import normal
from flax import linen as nn
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import DType, Array, NNInitFunc

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class EPSpDiagMPS_example1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    out_features: int = 2
    kernel_size: Sequence[int] = (3,)
    strides: Sequence[int] = (1,)
    padding: PaddingLike = ("VALID",)
    input_dilation: Union[None, int, Sequence[int]] = (1,)
    kernel_dilation: Union[None, int, Sequence[int]] = (1,)
    bond_dim_mps: int = 4
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_eps_first = EPSSharedFirstLayer if self.shared else EPSFirstLayer
        # ma_class_eps_middle = EPSSharedMiddleLayer if self.shared else EPSMiddleLayer

        model_first1d = ma_class_eps_first(
            self.hilbert,
            self.out_features,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
        )

        model_final1d = DiagMPSLayer(
            self.bond_dim_mps,
            self.kernel_init,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        x = model_first1d(x)
        x = model_final1d(x)
        return x


class EPSpMPS_example1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    out_features: int = 2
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
        ma_class_eps_first = EPSSharedFirstLayer if self.shared else EPSFirstLayer
        # ma_class_eps_middle = EPSSharedMiddleLayer if self.shared else EPSMiddleLayer

        model_first1d = ma_class_eps_first(
            self.hilbert,
            self.out_features,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
        )

        bond_dim = 4
        model_final1d = MPSPeriodicLayer(bond_dim)

        x = model_first1d(x)
        x = model_final1d(x)
        return x
