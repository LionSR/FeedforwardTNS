from typing import Any, Callable, Dict, Optional, Tuple, Union

from netket.stats import Stats
from netket.operator import DiscreteOperator
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from flax.core.scope import CollectionFilter

from netket.vqs import MCState as MCState


class MCStateReal(MCState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    