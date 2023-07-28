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
    # "operator",
    # "optimizer",
    "sampler",
    "utils",
    "vqs",
]

from . import jax

from . import (
    exact,
    callbacks,
    operator,
    models,
    sampler,
    vqs,
    utils,
    optimizer,
)


# Main applications
from .driver import VMC_Renyi
