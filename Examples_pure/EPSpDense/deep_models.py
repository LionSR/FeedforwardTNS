import jax.numpy as jnp

from netketx.models import EPSFirstLayer, EPSSharedFirstLayer
from netketx.models import EPSMiddleLayer, EPSSharedMiddleLayer

# from deep_eps import EPSFirstLayer, EPSSharedFirstLayer
# from deep_eps import EPSMiddleLayer, EPSSharedMiddleLayer
# from deep_eps import EPSFinalLayer, EPSSharedFinalLayer

from typing import Any, Sequence, Tuple, Union
from jax.nn.initializers import normal
from flax import linen as nn
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import DType, Array, NNInitFunc
from netket import nn as nknn

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class EPSpDense_example1d(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    shared: bool = False
    bond_dim_out: int = 2
    filter_shape: Sequence[int] = 1
    window_strides: Union[None, int, Sequence[int]] = 1
    padding: PaddingLike = "VALID"
    lhs_dilation: Union[None, int, Sequence[int]] = 1
    rhs_dilation: Union[None, int, Sequence[int]] = 1
    features_dense: int = 10
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""
    activation: Any = nknn.log_cosh
    """The nonlinear activation function."""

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
            param_dtype=self.param_dtype,
        )

        x = model_first(x)
        x = x.reshape((x.shape[0], -1))  # flatten
        x = nn.Dense(
            name="Dense",
            features=self.features_dense,
            param_dtype=self.param_dtype,
            # param_dtype=jnp.complex128,
            use_bias=False,
            kernel_init=self.kernel_init,
        )(x)
        x = self.activation(x)
        x = jnp.sum(x, axis=-1)
        return x
