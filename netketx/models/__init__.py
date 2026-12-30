"""Load only the requested model family and its dependencies."""

from importlib import import_module as _import_module

# This stdlib-only function shares its name with the submodule. Bind it once
# so the package attribute stays callable regardless of import order.
from .strings import strings

_families = {
    "mps": (
        *("MPSPeriodic", "MPSOpen", "DiagMPS"),
        *("MPDOPeriodic", "MPDOOpen", "DiagMPDO"),
    ),
    "sbs": (
        *("SnakeSBS", "Lines2DSBS", "Lifted2DSBS", "DiagSBS"),
        *("SnakeSBDO", "Lines2DSBDO", "Lifted2DSBDO", "DiagSBDO", "DiagSBDOLayer"),
    ),
    "eps": (
        *("EPS", "EPS_shared", "EPSFirstLayer", "EPSMiddleLayer", "EPSFinalLayer"),
        *("EPDO", "EPDO_shared", "EPDOFirstLayer"),
    ),
    "peps": ("PEPSOpen", "PEPSOpenExact", "PEPSOpenRotated", "PEPSOpenSketched"),
    "fermionic_pepdo": ("FermionicPEPDO",),
    "fermionic_peps": ("FermionicPEPS",),
    "pepdo": ("PEPDOOpen", "PEPDOOpenExact", "PEPDOOpenSketched"),
    "backflow": ("BackflowSBS", "DenseFeatures", "GraphFeatures"),
    "neural": ("RBM", "NDM", "Jastrow"),
    "product": ("Product",),
    "surgery": ("identity_start", "enlarge"),
}
_exports = {name: module for module, names in _families.items() for name in names}
__all__ = sorted({"strings", *_exports})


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
