from typing import Union
from flax.core.scope import CollectionFilter

from netket.operator import DiscreteOperator

from .state import free_energy_and_grad

from .state import MCMixedState



# fallback to the non-chunked version
@free_energy_and_grad.dispatch
def free_energy_and_grad_chunked(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    beta: Union[float, int],
    chunk_size: int,
    *,
    mutable: CollectionFilter,
):
    return free_energy_and_grad(vstate, operator, beta, None, mutable=mutable)