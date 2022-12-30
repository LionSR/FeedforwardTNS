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
from netket.utils.dispatch import TrueT



def finite_energy_and_grad(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    beta: Union[float, int],
    *,
    mutable: CollectionFilter = False,
) -> Tuple[Stats, PyTree]:
    return Ō, Ō_grad