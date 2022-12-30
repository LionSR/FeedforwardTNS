from typing import Callable, Tuple, Union
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

import numpy as np

from netket.vqs import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree, Array



def entropy_and_grad(
    vstate: MCMixedState,
    *,
    mutable: CollectionFilter = False,
) -> PyTree:

    return 1