import jax.numpy as jnp

from deep_epdo import EPDOFirstLayer, EPDOSharedFirstLayer
from deep_sbdo import DiagMPSLayer, DiagSBDOLayer

from typing import Sequence, Tuple, Union
from jax.nn.initializers import normal
from flax import linen as nn
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import DType, Array, NNInitFunc

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class deepEPpDiagMPDO_example1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    kernel_size: Sequence[int] = (3,)
    strides: Sequence[int] = (1,)
    padding: PaddingLike = "VALID"
    input_dilation: Union[None, int, Sequence[int]] = (1,)
    kernel_dilation: Union[None, int, Sequence[int]] = (1,)
    bond_dim_out: int = 2
    kraus_dim: int = 2
    bond_dim: int = 2
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_epdo_first = EPDOSharedFirstLayer if self.shared else EPDOFirstLayer

        ma_first = ma_class_epdo_first(
            self.hilbert,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
            self.bond_dim,
            self.kraus_dim,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        ma_final = DiagMPSLayer(
            self.bond_dim,
            self.kernel_init,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        x = ma_first(x)
        x = ma_final(x)
        return x


class deepEPpDiagSBDO(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    kernel_size: Sequence[int] = (3,)
    strides: Sequence[int] = (1,)
    padding: PaddingLike = "VALID"
    input_dilation: Union[None, int, Sequence[int]] = (1,)
    kernel_dilation: Union[None, int, Sequence[int]] = (1,)
    bond_dim_out: int = 2
    kraus_dim: int = 2
    num_strings: int = 2
    bond_dim: int = 2
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_epdo_first = EPDOSharedFirstLayer if self.shared else EPDOFirstLayer

        ma_first = ma_class_epdo_first(
            self.hilbert,
            self.kernel_size,
            self.strides,
            self.padding,
            self.input_dilation,
            self.kernel_dilation,
            self.bond_dim,
            self.kraus_dim,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        ma_final = DiagSBDOLayer(
            self.num_strings,
            self.bond_dim,
            self.kernel_init,
            param_dtype=self.param_dtype,
            kernel_init=self.kernel_init,
            log_mode=self.log_mode,
        )

        x = ma_first(x)
        x = ma_final(x)
        return x
