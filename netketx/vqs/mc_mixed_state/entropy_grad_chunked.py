from typing import Union
from flax.core.scope import CollectionFilter

from .state import MCMixedState
from .state import entropy_grad


@entropy_grad.dispatch
def entropy_grad_chunked(
    vstate: MCMixedState,
    chunk_size: int,
    *,
    mutable: CollectionFilter,
):
    return entropy_grad(vstate, None, mutable=mutable)