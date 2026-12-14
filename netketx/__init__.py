"""Load features independently: sampling must not import legacy VQS internals."""

from importlib import import_module

__all__ = ["callbacks", "sampler", "utils", "vqs"]


def __getattr__(name):
    if name == "VMC_Renyi":
        return import_module(".driver", __name__).VMC_Renyi
    if name in {
        *__all__,
        "driver",
        "exact",
        "jax",
        "models",
        "nn",
        "operator",
        "optimizer",
    }:
        return import_module(f".{name}", __name__)
    raise AttributeError(name)
