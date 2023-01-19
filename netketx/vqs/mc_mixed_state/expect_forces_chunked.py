from netket.operator import DiscreteOperator


from .state import MCMixedState
from .state import expect_and_forces_operator


# fallback to the non-chunked version
@expect_and_forces_operator.dispatch
def expect_and_forces_operator_nochunking(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    chunk_size: int,
    *args,
    **kwargs,
):
    return expect_and_forces_operator(vstate, operator, None, *args, **kwargs)


