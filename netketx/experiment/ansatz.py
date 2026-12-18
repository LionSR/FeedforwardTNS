"""Every variational family as a typed configuration that builds its Flax module.

Pure families return log ψ(s) (or ψ(s) with raw amplitudes); density-operator
families return log ρ̃(s, s') on the concatenated configuration.
"""

from typing import ClassVar, Literal, get_args

import jax.numpy as jnp
from flax import linen as nn

from netketx import models as m

from .config import Choice
from .problems import Problem


class Ansatz(Choice):
    mixed: ClassVar[bool] = False
    dtype: Literal["float32", "float64", "complex64", "complex128"] = "float64"

    def module(self, problem: Problem, hi, *, log: bool = True) -> nn.Module:
        return self._module(
            problem, hi, dict(param_dtype=jnp.dtype(self.dtype), log_mode=log)
        )

    def _module(self, problem: Problem, hi, common: dict) -> nn.Module:
        raise NotImplementedError

    @property
    def surgery(self) -> str:
        """The parameter layout that identity starts and growth understand."""
        return type(self).__name__

    def identity(self, params, problem: Problem):
        """Parameters moved near the maximally mixed state."""
        return m.identity_start(
            self.surgery,
            params,
            n_sites=problem.n_sites,
            pbc=problem.pbc,
            bond_dim=getattr(self, "bond_dim", None),
            kraus_dim=getattr(self, "kraus_dim", None),
            dtype=jnp.dtype(self.dtype),
        )

    def grow(self, small: Ansatz, small_params, params, problem: Problem):
        """``params`` with the trained ``small_params`` in their leading block."""
        return m.enlarge(
            self.surgery,
            small_params,
            params,
            pbc=problem.pbc,
            dtype=jnp.dtype(self.dtype),
            bond_dim=getattr(self, "bond_dim", None),
            bond_dim_old=getattr(small, "bond_dim", None),
            num_strings=getattr(self, "strings", None),
            kraus_dim=getattr(self, "kraus_dim", None),
            initial_overlap=getattr(self, "initial_overlap", 0.0),
            use_visible_bias=getattr(self, "visible_bias", True),
            use_hidden_bias=getattr(self, "hidden_bias", True),
            use_ancilla_bias=getattr(self, "ancilla_bias", True),
        )


class Mixed(Ansatz):
    mixed: ClassVar[bool] = True
    kraus_dim: int = 2


def _plaquette(a: EPS | EPDO, problem: Problem) -> dict:
    return dict(
        filter_shape=(a.width,) * problem.dim,
        window_strides=(a.stride,) * problem.dim,
        lhs_dilation=(a.dilation,) * problem.dim,
        rhs_dilation=(a.dilation,) * problem.dim,
        padding="CIRCULAR" if problem.pbc else "VALID",
    )


type Pattern = Literal["lines", "loops", "diagonals", "snakes"]


def _backflow(a: BackflowSBS | BackflowSBDO, problem: Problem, hi, common: dict):
    """String-bond state whose site tensors are corrected by encoder features."""
    if not common["log_mode"]:
        raise ValueError("Backflow string-bond states return log amplitudes only.")
    if problem.dim != 2:
        raise ValueError("Backflow string-bond states need a square lattice: dim=2.")
    dtype = common["param_dtype"]
    # Loops are cycles; lines and diagonals are cycles on a torus; snakes never.
    cyclic = {p == "loops" or (problem.pbc and p != "snakes") for p in a.patterns}
    if len(cyclic) != 1:
        raise ValueError(f"{a.patterns} mixes open and closed strings.")
    match a.encoder:
        case "none":
            encoder = None
        case "dense":
            encoder = m.DenseFeatures(features=a.features, param_dtype=dtype)
        case "graph":
            edges = tuple(map(tuple, problem.lattice().edges()))
            encoder = m.GraphFeatures(edges, features=a.features, param_dtype=dtype)
    shape = (problem.L,) * problem.dim
    return m.BackflowSBS(
        hi,
        tuple(
            p for name in a.patterns for p in m.strings(shape, name, pbc=problem.pbc)
        ),
        a.bond_dim,
        encoder,
        kraus_dim=a.kraus_dim if a.mixed else None,
        closed=cyclic.pop(),
        param_dtype=dtype,
        initial_overlap=getattr(a, "initial_overlap", 0.0),
    )


# Pure states.


class MPS(Ansatz):
    bond_dim: int = 4

    def _module(self, problem, hi, common):
        cls = m.MPSPeriodic if problem.pbc else m.MPSOpen
        return cls(hi, self.bond_dim, **common)


class DiagMPS(Ansatz):
    bond_dim: int = 4

    def _module(self, problem, hi, common):
        return m.DiagMPS(hi, self.bond_dim, **common)


class SnakeSBS(Ansatz):
    bond_dim: int = 4
    strings: int = 2

    def _module(self, problem, hi, common):
        return m.SnakeSBS(hi, self.bond_dim, self.strings, pbc=problem.pbc, **common)


class LinesSBS(Ansatz):
    bond_dim: int = 4

    def _module(self, problem, hi, common):
        return m.Lines2DSBS(hi, self.bond_dim, pbc=problem.pbc, **common)


class LiftedSBS(Ansatz):
    bond_dim: int = 4

    def _module(self, problem, hi, common):
        return m.Lifted2DSBS(hi, self.bond_dim, pbc=problem.pbc, **common)


class DiagSBS(Ansatz):
    bond_dim: int = 4
    strings: int = 2

    def _module(self, problem, hi, common):
        return m.DiagSBS(hi, num_strings=self.strings, bond_dim=self.bond_dim, **common)


class BackflowSBS(Ansatz):
    """Strings along every listed pattern; the encoder adds features to each tensor."""

    bond_dim: int = 4
    patterns: tuple[Pattern, ...] = ("lines",)
    encoder: Literal["none", "dense", "graph"] = "none"
    features: int = 4

    _module = _backflow


class PEPS(Ansatz):
    bond_dim: int = 4
    c: int = 2
    """Boundary bond dimension of the contraction, in units of bond_dim."""
    exact: bool = False

    @property
    def surgery(self):
        return "PEPSExact" if self.exact else "PEPS"

    def _module(self, problem, hi, common):
        if self.exact:
            return m.PEPSOpenExact(hi, self.bond_dim, **common)
        return m.PEPSOpen(hi, self.bond_dim, c=self.c, **common)


class EPS(Ansatz):
    width: int = 3
    stride: int = 1
    dilation: int = 1
    shared: bool = False

    def _module(self, problem, hi, common):
        cls = m.EPS_shared if self.shared else m.EPS
        return cls(hi, **_plaquette(self, problem), **common)


class RBM(Ansatz):
    alpha: float = 1.0
    visible_bias: bool = True
    hidden_bias: bool = True

    def _module(self, problem, hi, common):
        return m.RBM(
            alpha=self.alpha,
            use_visible_bias=self.visible_bias,
            use_hidden_bias=self.hidden_bias,
            **common,
        )


class Jastrow(Ansatz):
    dtype: Literal["float32", "float64", "complex64", "complex128"] = "complex128"

    def _module(self, problem, hi, common):
        return m.Jastrow(**common)


class DeepEPS(Ansatz):
    """Three 2 x 2 plaquette layers; each side must have at least four sites."""

    features: int = 2

    def _module(self, problem, hi, common):
        if problem.dim != 2 or problem.L < 4:
            raise ValueError("DeepEPS needs at least a 4 x 4 square.")
        log_mode, dtype = common["log_mode"], common["param_dtype"]
        return nn.Sequential(
            (
                m.EPSFirstLayer(hi, self.features, (2, 2), param_dtype=dtype),
                m.EPSMiddleLayer(self.features + 1, (2, 2), param_dtype=dtype),
                m.EPSFinalLayer((2, 2), param_dtype=dtype, log_mode=log_mode),
            )
        )


class EPSxRBM(Ansatz):
    eps: EPS = EPS()
    rbm: RBM = RBM()

    def _module(self, problem, hi, common):
        return m.Product(
            (
                self.eps.module(problem, hi, log=common["log_mode"]),
                self.rbm.module(problem, hi, log=common["log_mode"]),
            ),
            log_mode=common["log_mode"],
        )


# Density operators.


class MPDO(Mixed):
    bond_dim: int = 4

    def _module(self, problem, hi, common):
        cls = m.MPDOPeriodic if problem.pbc else m.MPDOOpen
        return cls(hi, self.bond_dim, kraus_dim=self.kraus_dim, **common)


class DiagMPDO(Mixed):
    bond_dim: int = 4

    def _module(self, problem, hi, common):
        return m.DiagMPDO(hi, self.bond_dim, kraus_dim=self.kraus_dim, **common)


class SnakeSBDO(Mixed):
    bond_dim: int = 4
    strings: int = 2

    def _module(self, problem, hi, common):
        return m.SnakeSBDO(
            hi,
            self.bond_dim,
            kraus_dim=self.kraus_dim,
            num_strings=self.strings,
            pbc=problem.pbc,
            **common,
        )


class LinesSBDO(Mixed):
    bond_dim: int = 4

    def _module(self, problem, hi, common):
        return m.Lines2DSBDO(
            hi, self.bond_dim, kraus_dim=self.kraus_dim, pbc=problem.pbc, **common
        )


class LiftedSBDO(Mixed):
    bond_dim: int = 4

    def _module(self, problem, hi, common):
        return m.Lifted2DSBDO(
            hi, self.bond_dim, kraus_dim=self.kraus_dim, pbc=problem.pbc, **common
        )


class DiagSBDO(Mixed):
    bond_dim: int = 4
    strings: int = 2

    def _module(self, problem, hi, common):
        return m.DiagSBDO(
            hi,
            self.bond_dim,
            kraus_dim=self.kraus_dim,
            num_strings=self.strings,
            **common,
        )


class BackflowSBDO(Mixed):
    """Purified BackflowSBS: one ancillary index of size kraus_dim per visit."""

    bond_dim: int = 4
    patterns: tuple[Pattern, ...] = ("lines",)
    encoder: Literal["none", "dense", "graph"] = "none"
    features: int = 4
    initial_overlap: float = 0.0
    """Overlap of the two ancillary reference states; nonzero avoids exact nodes."""

    _module = _backflow

    @property
    def surgery(self):
        return "BackflowSBS"


class PEPDO(Mixed):
    bond_dim: int = 2
    c: int = 2
    exact: bool = False

    @property
    def surgery(self):
        return "PEPDOExact" if self.exact else "PEPDO"

    def _module(self, problem, hi, common):
        if self.exact:
            return m.PEPDOOpenExact(hi, self.bond_dim, self.kraus_dim, **common)
        return m.PEPDOOpen(hi, self.bond_dim, self.kraus_dim, c=self.c, **common)


class EPDO(Mixed):
    width: int = 3
    stride: int = 1
    dilation: int = 1
    shared: bool = False

    def _module(self, problem, hi, common):
        cls = m.EPDO_shared if self.shared else m.EPDO
        return cls(hi, **_plaquette(self, problem), kraus_dim=self.kraus_dim, **common)


class NDM(Mixed):
    """Neural density matrix (Torlai and Melko); ``ancilla`` is its ancilla density."""

    alpha: float = 1.0
    ancilla: float = 1.0
    visible_bias: bool = True
    hidden_bias: bool = True
    ancilla_bias: bool = True

    def _module(self, problem, hi, common):
        return m.NDM(
            alpha=self.alpha,
            beta=self.ancilla,
            use_visible_bias=self.visible_bias,
            use_hidden_bias=self.hidden_bias,
            use_ancilla_bias=self.ancilla_bias,
            **common,
        )


class DeepEPDO(Mixed):
    """A 2 x 2 plaquette layer feeding a diagonal string-bond layer."""

    bond_dim: int = 2

    def _module(self, problem, hi, common):
        dtype = common["param_dtype"]
        return nn.Sequential(
            (
                m.EPDOFirstLayer(
                    hi, (2, 2), kraus_dim=self.kraus_dim, param_dtype=dtype
                ),
                m.DiagSBDOLayer(bond_dim=self.bond_dim, **common),
            )
        )


class EPDOxNDM(Mixed):
    epdo: EPDO = EPDO()
    ndm: NDM = NDM()

    def _module(self, problem, hi, common):
        log = common["log_mode"]
        return m.Product(
            (
                self.epdo.module(problem, hi, log=log),
                self.ndm.module(problem, hi, log=log),
            ),
            log_mode=log,
        )


type AnyAnsatz = (
    MPS | DiagMPS | SnakeSBS | LinesSBS | LiftedSBS | DiagSBS | BackflowSBS | PEPS
    | EPS | RBM | Jastrow | DeepEPS | EPSxRBM
    | MPDO | DiagMPDO | SnakeSBDO | LinesSBDO | LiftedSBDO | DiagSBDO | BackflowSBDO
    | PEPDO | EPDO
    | NDM | DeepEPDO | EPDOxNDM
)  # fmt: skip

FAMILIES: tuple[type[Ansatz], ...] = get_args(AnyAnsatz.__value__)
