# enable x64 on jax
# must be done at startup.
from jax.config import config

config.update("jax_enable_x64", True)
del config

# from ._version import version as __version__  # noqa: F401

# from . import utils
# from .utils import config

__all__ = [
    # "exact",
    # "graph",
    "callbacks",
    # "hilbert",
    # "operator",
    # "optimizer",
    # "sampler",
    # "stats",
    "utils",
    "vqs",
    # "nn",
]

# from . import jax
# from . import stats

# from . import graph
# from . import hilbert

# from . import nn

from . import (
    exact,
    callbacks,
    # logging,
    operator,
    models,
    sampler,
    vqs,
    # optimizer,
    utils,
)


# Main applications
from .driver import VMC_Mixed

# from .driver import VMC
# from .driver import SteadyState
