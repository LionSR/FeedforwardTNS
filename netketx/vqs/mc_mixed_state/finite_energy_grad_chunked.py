from typing import Union
from flax.core.scope import CollectionFilter

from netket.operator import DiscreteOperator

from .state import MCMixedState
from .state import finite_energy_and_grad


# fallback to the non-chunked version
@finite_energy_and_grad.dispatch
def finite_energy_and_grad_chunked(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    Etarget: Union[float, int],
    lamda: Union[float, int],
    chunk_size: int,
    *,
    mutable: CollectionFilter,
):
    return finite_energy_and_grad(vstate, operator, Etarget, lamda, None, mutable=mutable)