from .state import MCMixedStateReal
from .state import entropy_sample, purity_sample


# fallback to the non-chunked version
@entropy_sample.dispatch
def entropy_sample_chunked(
    vstate: MCMixedStateReal,
    chunk_size: int,
    *args,
    **kwargs,
):
    return entropy_sample(vstate, None, *args, **kwargs)


# fallback to the non-chunked version
@purity_sample.dispatch
def purity_sample_chunked(
    vstate: MCMixedStateReal,
    chunk_size: int,
    *args,
    **kwargs,
):
    return purity_sample(vstate, None, *args, **kwargs)
