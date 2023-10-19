import jax.numpy as jnp

from deep_epdo import EPDOFirstLayer, EPDOSharedFirstLayer

# from deep_epdo_conv import EPDOFirstLayer, EPDOSharedFirstLayer
from deep_sbdo import DiagMPDOLayer, DiagSBDOLayer, MixedDenseLayer

from typing import Sequence, Tuple, Union
from jax.nn.initializers import normal
from flax import linen as nn
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import DType, Array, NNInitFunc

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class deepEPpDiagMPDO(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    filter_shape: Sequence[int] = 1
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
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
            hilbert=self.hilbert,
            filter_shape=self.filter_shape,
            window_strides=self.window_strides,
            padding=self.padding,
            lhs_dilation=self.lhs_dilation,
            rhs_dilation=self.rhs_dilation,
            bond_dim_out=self.bond_dim_out,
            kraus_dim=self.kraus_dim,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        ma_final = DiagMPDOLayer(
            bond_dim=self.bond_dim,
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
    filter_shape: Sequence[int] = 1
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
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
            hilbert=self.hilbert,
            filter_shape=self.filter_shape,
            window_strides=self.window_strides,
            padding=self.padding,
            lhs_dilation=self.lhs_dilation,
            rhs_dilation=self.rhs_dilation,
            bond_dim_out=self.bond_dim_out,
            kraus_dim=self.kraus_dim,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        ma_final = DiagSBDOLayer(
            num_strings=self.num_strings,
            bond_dim=self.bond_dim,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        x = ma_first(x)
        x = ma_final(x)
        return x


class deepEPpDense(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    filter_shape: Sequence[int] = 1
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    bond_dim_out: int = 2
    kraus_dim: int = 2
    features: int = 2
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        ma_class_epdo_first = EPDOSharedFirstLayer if self.shared else EPDOFirstLayer

        ma_first = ma_class_epdo_first(
            hilbert=self.hilbert,
            filter_shape=self.filter_shape,
            window_strides=self.window_strides,
            padding=self.padding,
            lhs_dilation=self.lhs_dilation,
            rhs_dilation=self.rhs_dilation,
            bond_dim_out=self.bond_dim_out,
            kraus_dim=self.kraus_dim,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
        )

        ma_final = MixedDenseLayer(
            features=self.features,
            kernel_init=self.kernel_init,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        x = ma_first(x)
        x = ma_final(x)
        return x
