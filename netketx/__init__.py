"""Load features independently: sampling must not import the VQS internals."""

from importlib import import_module

__all__ = ["callbacks", "experiment", "sampler", "vqs"]


def __getattr__(name):
    if name == "VMC_Renyi":
        return import_module(".driver", __name__).VMC_Renyi
    if name in {
        *__all__,
        "driver",
        "jax",
        "models",
        "nn",
        "observable",
        "operator",
        "optimizer",
    }:
        return import_module(f".{name}", __name__)
    raise AttributeError(name)
