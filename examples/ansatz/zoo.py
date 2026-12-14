"""Every tensor-network ansatz family in netketx, built for an open L x L spin lattice.

Each entry maps a name to ``build(hilbert, size)``. ``size`` is the bond dimension,
except for EPS/EPDO (plaquette width) and RBM/NDM (hidden-unit density). Pure
models return log ψ(s); mixed models return log ρ̃(s, s') on the concatenated
configuration and have Kraus dimension 2.
"""

from collections.abc import Callable
from math import isqrt

from flax import linen as nn
from netket.hilbert import Spin

from netketx import models as m

type Builder = Callable[[Spin, int], nn.Module]


class Product(nn.Module):
    """Multiply the amplitudes of models that read the same configuration."""

    factors: tuple[nn.Module, ...]

    def __call__(self, x):
        return sum(factor(x) for factor in self.factors)


def _deep_eps(hi: Spin, size: int) -> nn.Module:
    # Three 2 x 2 VALID layers shrink each side by three sites.
    if isqrt(hi.size) < 4:
        raise ValueError("DeepEPS needs at least a 4 x 4 lattice.")
    plaquette = (2, 2)
    return nn.Sequential(
        (
            m.EPSFirstLayer(hi, size, plaquette),
            m.EPSMiddleLayer(size + 1, plaquette),
            m.EPSFinalLayer(plaquette, log_mode=True),
        )
    )


PURE: dict[str, Builder] = {
    "MPSOpen": lambda hi, D: m.MPSOpen(hi, D, log_mode=True),
    "MPSPeriodic": lambda hi, D: m.MPSPeriodic(hi, D, log_mode=True),
    "DiagMPS": lambda hi, D: m.DiagMPS(hi, D, log_mode=True),
    "SnakeSBS": lambda hi, D: m.SnakeSBS(hi, D, num_strings=2, log_mode=True),
    "Lines2DSBS": lambda hi, D: m.Lines2DSBS(hi, D, log_mode=True),
    "Lifted2DSBS": lambda hi, D: m.Lifted2DSBS(hi, D, log_mode=True),
    "DiagSBS": lambda hi, D: m.DiagSBS(hi, bond_dim=D, log_mode=True),
    "PEPSOpen": lambda hi, D: m.PEPSOpen(hi, D, log_mode=True),
    "EPS": lambda hi, w: m.EPS(hi, (w, w), log_mode=True),
    "EPS_shared": lambda hi, w: m.EPS_shared(hi, (w, w), log_mode=True),
    "RBM": lambda hi, alpha: m.RBM(alpha=alpha, log_mode=True),
    "DeepEPS": _deep_eps,
    "EPSxRBM": lambda hi, w: Product(
        (m.EPS(hi, (w, w), log_mode=True), m.RBM(alpha=1, log_mode=True))
    ),
}

MIXED: dict[str, Builder] = {
    "MPDOOpen": lambda hi, D: m.MPDOOpen(hi, D, log_mode=True),
    "MPDOPeriodic": lambda hi, D: m.MPDOPeriodic(hi, D, log_mode=True),
    "DiagMPDO": lambda hi, D: m.DiagMPDO(hi, D, log_mode=True),
    "SnakeSBDO": lambda hi, D: m.SnakeSBDO(hi, D, log_mode=True),
    "Lines2DSBDO": lambda hi, D: m.Lines2DSBDO(hi, D, log_mode=True),
    "Lifted2DSBDO": lambda hi, D: m.Lifted2DSBDO(hi, D, log_mode=True),
    "DiagSBDO": lambda hi, D: m.DiagSBDO(hi, D, log_mode=True),
    "PEPDOOpen": lambda hi, D: m.PEPDOOpen(hi, D, kraus_dim=2, log_mode=True),
    "EPDO": lambda hi, w: m.EPDO(hi, (w, w), log_mode=True),
    "EPDO_shared": lambda hi, w: m.EPDO_shared(hi, (w, w), log_mode=True),
    "NDM": lambda hi, alpha: m.NDM(alpha=alpha, beta=1, log_mode=True),
    "DeepEPDO": lambda hi, D: nn.Sequential(
        (m.EPDOFirstLayer(hi, (2, 2)), m.DiagSBDOLayer(bond_dim=D, log_mode=True))
    ),
    "EPDOxNDM": lambda hi, w: Product(
        (m.EPDO(hi, (w, w), log_mode=True), m.NDM(alpha=1, beta=1, log_mode=True))
    ),
}


def build(name: str, hilbert: Spin, size: int, *, mixed: bool = False) -> nn.Module:
    """Instantiate one ansatz; mixed selects the density-operator families."""
    table = MIXED if mixed else PURE
    if name not in table:
        kind = "mixed" if mixed else "pure"
        raise ValueError(
            f"{name!r} is not a {kind} ansatz; choose from {', '.join(table)}."
        )
    return table[name](hilbert, size)
