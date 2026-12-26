"""NetKet's neural models with raw amplitudes as an option.

NetKet's models return the logarithm of the amplitude or of the matrix element.
Here that is ``log_mode=True``, and by default its exponential is returned.
"""

import jax.numpy as jnp
import netket as nk
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import NNInitFunc

from ._base import option


class _Exponential(nn.Module):
    """Takes the exponential of what the next base class, a NetKet model, returns."""

    log_mode: bool = option(False)
    """Whether to return the logarithm."""

    def __call__(self, x):
        log = super().__call__(x)
        return log if self.log_mode else jnp.exp(log)


class RBM(_Exponential, nk.models.RBM):
    """The restricted Boltzmann machine `netket.models.RBM`."""


class NDM(_Exponential, nk.models.NDM):
    """The neural density matrix `netket.models.NDM` (PRL 120, 240503), for real
    parameters, with a larger default spread of the initial parameters."""

    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    bias_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the hidden biases."""
    visible_bias_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the visible biases."""


class Jastrow(_Exponential, nk.models.Jastrow):
    """The Jastrow state `netket.models.Jastrow`."""
