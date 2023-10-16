import jax.numpy as jnp

from netket.models import RBM
from netketx.models import EPS, Lifted2DSBS

from typing import Sequence, Tuple, Union
from jax.nn.initializers import normal
from flax import linen as nn
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import DType, Array, NNInitFunc

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class SBSaEPS(nn.Module):
    hilbert: HomogeneousHilbert
    pbc: bool
    bond_dim: int
    filter_shape: Sequence[int]
    padding: PaddingLike = "VALID"
    window_strides: Union[None, int, Sequence[int]] = 1
    dilation: int = 1
    param_dtype: DType = jnp.float64
    kernel_init: NNInitFunc = normal(stddev=0.01)
    log_mode: bool = False

    @nn.compact
    def __call__(self, x: Array):
        sbs = Lifted2DSBS(
            name="SBS",
            hilbert=self.hilbert,
            pbc=self.pbc,
            bond_dim=self.bond_dim,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        eps = EPS(
            name="EPS",
            hilbert=self.hilbert,
            filter_shape=self.filter_shape,
            window_strides=self.window_strides,
            rhs_dilation=self.dilation,
            padding=self.padding,
            param_dtype=self.param_dtype,
            log_mode=self.log_mode,
        )

        return sbs(x) * eps(x)


class RBMaEPS(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    filter_shape: Sequence[int]
    alpha: Union[float, int] = 1.0
    padding: PaddingLike = "VALID"
    window_strides: Union[None, int, Sequence[int]] = 1
    dilation: int = 1
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""

    @nn.compact
    def __call__(self, x: Array):
        rbm = RBM(
            name="RBM",
            alpha=self.alpha,
            param_dtype=self.param_dtype,
            use_hidden_bias=False,
            use_visible_bias=False,
        )

        eps = EPS(
            name="EPS",
            hilbert=self.hilbert,
            filter_shape=self.filter_shape,
            window_strides=self.window_strides,
            rhs_dilation=self.dilation,
            padding=self.padding,
            param_dtype=self.param_dtype,
            log_mode=True,
        )

        return rbm(x) + eps(x)


class EPS_longrange(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    filter_shape: Sequence[int]
    padding: PaddingLike = "VALID"
    window_strides: Union[None, int, Sequence[int]] = 1
    dilation1: int = 1
    dilation2: int = 1
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    param_dtype: DType = jnp.float64
    """The dtype of the parameters."""

    @nn.compact
    def __call__(self, x: Array):
        eps1 = EPS(
            name="EPS1",
            hilbert=self.hilbert,
            filter_shape=self.filter_shape,
            window_strides=self.window_strides,
            rhs_dilation=self.dilation1,
            padding=self.padding,
            param_dtype=self.param_dtype,
        )

        eps2 = EPS(
            name="EPS2",
            hilbert=self.hilbert,
            filter_shape=self.filter_shape,
            window_strides=self.window_strides,
            rhs_dilation=self.dilation2,
            padding=self.padding,
            param_dtype=self.param_dtype,
        )

        return eps1(x) * eps2(x)
