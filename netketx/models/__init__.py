"""Load only the requested model family and its dependencies."""

from importlib import import_module as _import_module

# This stdlib-only function shares its name with the submodule. Bind it once
# so the package attribute stays callable regardless of import order.
from .strings import strings

_families = {
    "jastrow": ("Jastrow", "Jastrow_nobias"),
    "mps": ("MPSPeriodic", "MPSOpen", "DiagMPS"),
    "mps_netket": ("MPSPeriodicNK",),
    "mpdo": ("MPDOPeriodic", "MPDOOpen", "DiagMPDO", "DiagMPDO_scan", "DiagMPDO_take"),
    "mpdo_suboptimal": ("MPDOPeriodic_suboptimal", "MPDOOpen_suboptimal"),
    "mpdo_netket": ("MPDOPeriodicNK", "DiagMPDONK"),
    "sbs": ("SnakeSBS", "Lines2DSBS", "Lifted2DSBS", "DiagSBS", "DiagSBS_take"),
    "sbdo": (
        "SnakeSBDO",
        "Lines2DSBDO",
        "Lifted2DSBDO",
        "DiagSBDO",
        "DiagSBDO_scan",
        "DiagSBDO_einsum",
    ),
    "eps": ("EPS", "EPS_shared"),
    "epdo": ("EPDO", "EPDO_shared"),
    "deep_eps": (
        "EPSFirstLayer",
        "EPSSharedFirstLayer",
        "EPSMiddleLayer",
        "EPSSharedMiddleLayer",
        "EPSFinalLayer",
        "EPSSharedFinalLayer",
    ),
    "deep_epdo": ("EPDOFirstLayer", "EPDOSharedFirstLayer"),
    "deep_sbdo": ("DiagSBDOLayer", "DiagMPDOLayer"),
    "rbm": ("RBM", "RBMModPhase", "RBMSymm"),
    "ndm": ("NDM", "NDMSym", "NDMComplex"),
    "peps": ("AbstractPEPSOpen", "PEPSOpenDummy", "PEPSOpen", "PEPSOpenExact"),
    "pepdo": ("AbstractPEPDOOpen", "PEPDOOpenDummy", "PEPDOOpen", "PEPDOOpenExact"),
    "utils": ("get_orderings_2d_pure", "get_orderings_2d_mixed", "maybe_broadcast"),
    "backflow": ("BackflowSBS", "DenseFeatures", "GraphFeatures"),
}
_exports = {name: module for module, names in _families.items() for name in names}
# Preserve the historical wildcard exports (backflow and strings were explicit).
__all__ = sorted(name for name, module in _exports.items() if module != "backflow")


def __getattr__(name):
    if name == "backflow":
        return _import_module(".backflow", __name__)
    if name not in _exports:
        raise AttributeError(name)
    value = getattr(_import_module(f".{_exports[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _exports.keys() | {"backflow"})
