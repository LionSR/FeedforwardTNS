"""What the tensor-network models have in common.

Every network comes in two versions: a pure state, whose amplitude reads one
configuration, and a density operator, whose matrix element reads a row and a
column configuration. The tensors of a density operator have one more axis at
the end, the Kraus axis, over which they are contracted with their conjugates.
Both versions share one implementation and differ in the kernel that contracts
the tensors.
"""

from dataclasses import field
from typing import Any

import jax.numpy as jnp
from flax import linen as nn
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc

from .utils import local_indices


def option(default):
    """A keyword-only field, so that a subclass can add positional ones."""
    return field(default=default, kw_only=True)


class TensorLayer(nn.Module):
    """A module whose parameters are stored relative to a reference point."""

    param_dtype: Any = option(jnp.float64)
    """The dtype of the parameters."""
    kernel_init: NNInitFunc = option(normal(stddev=0.01))
    """Initializer for the parameters."""

    def tensor(self, name, shape, reference=1):
        """The parameter ``name`` plus its reference point."""
        return self.param(name, self.kernel_init, shape, self.param_dtype) + reference


class TensorNetwork(TensorLayer):
    """A network that reads configurations: a pure state, or a `DensityOperator`."""

    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""

    kraus = ()
    """Shape of the Kraus axis: empty for a pure state."""

    def labels(self, x):
        """The local indices of the configurations ``x``, and their batch shape.

        The indices are a list of arrays [batch, sites]: one for a pure state, and
        one for the rows and one for the columns of a density operator.
        """
        labels, batch_shape = local_indices(self.hilbert, x)
        layers = jnp.split(labels, 2, axis=-1) if self.kraus else [labels]
        return layers, batch_shape


class DensityOperator(TensorNetwork):
    """A density operator; subclasses have a field ``kraus_dim``."""

    @property
    def kraus(self):
        return (self.kraus_dim,)
