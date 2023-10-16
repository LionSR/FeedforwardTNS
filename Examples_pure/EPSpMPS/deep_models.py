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
    bond_dim_out: int = 2
    filter_shape: Sequence[int]
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    bond_dim_mps: int = 4
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_eps_first = EPSSharedFirstLayer if self.shared else EPSFirstLayer
        # ma_class_eps_middle = EPSSharedMiddleLayer if self.shared else EPSMiddleLayer

        model_first = ma_class_eps_first(
            self.hilbert,
            self.bond_dim_out,
            self.filter_shape,
            self.window_strides,
            self.padding,
            self.lhs_dilation,
            self.rhs_dilation,
        )

        model_final = DiagMPSLayer(
            self.bond_dim_mps,
            self.kernel_init,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        x = model_first(x)
        x = model_final(x)
        return x


class EPSpMPS_example1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    bond_dim_out: int = 2
    filter_shape: Sequence[int]
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""

    @nn.compact
    def __call__(self, x: Array):
        ma_class_eps_first = EPSSharedFirstLayer if self.shared else EPSFirstLayer
        # ma_class_eps_middle = EPSSharedMiddleLayer if self.shared else EPSMiddleLayer

        model_first = ma_class_eps_first(
            self.hilbert,
            self.bond_dim_out,
            self.filter_shape,
            self.window_strides,
            self.padding,
            self.lhs_dilation,
            self.rhs_dilation,
        )

        bond_dim = 4
        model_final = MPSPeriodicLayer(bond_dim)

        x = model_first(x)
        x = model_final(x)
        return x
