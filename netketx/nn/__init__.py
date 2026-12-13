"""Load array, activation, scan and decomposition helpers independently."""

from importlib import import_module as _import_module

_families = {
    "utils": ("to_array", "to_matrix"),
    "activation": ("custom_log",),
    "svd_safe_eigh": (
        "svd_eigh",
        "svd_truncated_static_eigh",
        "tensor_svd_eigh",
        "tensor_svd_truncated_eigh",
    ),
    "svd_safe": ("svd", "svd_truncated_static", "tensor_svd", "tensor_svd_truncated"),
    "nested_scan": ("nested_checkpoint_scan",),
    "linalg_ops": (),
}
_exports = {name: module for module, names in _families.items() for name in names}
__all__ = [*_families, *_exports]


def __getattr__(name):
    if name in _families:
        return _import_module(f".{name}", __name__)
    if name not in _exports:
        raise AttributeError(name)
    value = getattr(_import_module(f".{_exports[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
