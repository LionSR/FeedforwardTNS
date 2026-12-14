"""Model cases for bench_models.py: ``(name, factory, mixed)`` triples.

``factory()`` builds the flax module on demand, so listing the cases imports neither netket nor
netketx (importing netket starts an XLA client with one thread per core).
"""

from __future__ import annotations

from typing import Callable, Iterator

Case = tuple[str, Callable[[], object], bool]


def _spin(n: int):
    import netket as nk

    return nk.hilbert.Spin(0.5, n)


class _LazyModels:
    """``m.MPSOpen`` imports netketx on first use."""

    def __getattr__(self, name):
        import netketx as nkx

        return getattr(nkx.models, name)


m = _LazyModels()


def DeepEPS2D(hilbert, **kwargs):
    return _deep_modules()[0](hilbert=hilbert, **kwargs)


def DeepEPDOpDiagSBDO(hilbert, **kwargs):
    return _deep_modules()[1](hilbert=hilbert, **kwargs)


def _deep_modules():
    """The two composite modules, defined lazily so that importing this file stays cheap."""
    from flax import linen as nn

    class DeepEPS2D(nn.Module):
        """Three plaquette layers of one filter size (8x8 with 3x3: 8 -> 6 -> 4 -> 2)."""

        hilbert: object
        bond_dim_out: int = 4
        filter: int = 3

        @nn.compact
        def __call__(self, x):
            f = (self.filter, self.filter)
            h = m.EPSFirstLayer(hilbert=self.hilbert, bond_dim_out=self.bond_dim_out, filter_shape=f)(x)
            h = m.EPSMiddleLayer(bond_dim_out=self.bond_dim_out, filter_shape=f)(h)
            return m.EPSFinalLayer(filter_shape=f, log_mode=True)(h)


    class DeepEPDOpDiagSBDO(nn.Module):
        """An EPDO first layer followed by a diagonal string-bond density-operator layer."""

        hilbert: object
        bond_dim_out: int = 4
        kraus_dim: int = 2
        num_strings: int = 2
        bond_dim: int = 4

        @nn.compact
        def __call__(self, x):
            h = m.EPDOFirstLayer(hilbert=self.hilbert, filter_shape=(3, 3), bond_dim_out=self.bond_dim_out, kraus_dim=self.kraus_dim)(x)
            return m.DiagSBDOLayer(num_strings=self.num_strings, bond_dim=self.bond_dim, log_mode=True)(h)

    return DeepEPS2D, DeepEPDOpDiagSBDO


def table_cases() -> Iterator[Case]:
    """The sizes of the PR #6 table: one representative per model family."""
    L = True
    yield "MPSOpen N64 D16", lambda: m.MPSOpen(_spin(64), bond_dim=16, log_mode=L), False
    yield "MPSPeriodic N64 D16", lambda: m.MPSPeriodic(_spin(64), bond_dim=16, log_mode=L), False
    yield "MPDOOpen N32 D8 K4", lambda: m.MPDOOpen(_spin(32), bond_dim=8, kraus_dim=4, log_mode=L), True
    yield "MPDOPeriodic N16 D6 K2", lambda: m.MPDOPeriodic(_spin(16), bond_dim=6, kraus_dim=2, log_mode=L), True
    yield "SnakeSBS N64 D8 S4", lambda: m.SnakeSBS(_spin(64), bond_dim=8, num_strings=4, log_mode=L), False
    yield "Lifted2DSBS N64 D8", lambda: m.Lifted2DSBS(_spin(64), bond_dim=8, log_mode=L), False
    yield "Lines2DSBS N64 D8", lambda: m.Lines2DSBS(_spin(64), bond_dim=8, log_mode=L), False
    yield "SnakeSBDO N36 D6 K2 S2", lambda: m.SnakeSBDO(_spin(36), bond_dim=6, kraus_dim=2, num_strings=2, log_mode=L), True
    yield "Lines2DSBDO N36 D6 K2", lambda: m.Lines2DSBDO(_spin(36), bond_dim=6, kraus_dim=2, log_mode=L), True
    yield "DiagSBS N64 D16 S2", lambda: m.DiagSBS(_spin(64), num_strings=2, bond_dim=16, log_mode=L), False
    yield "DiagSBDO N64 D8 K4 S2", lambda: m.DiagSBDO(_spin(64), num_strings=2, bond_dim=8, kraus_dim=4, log_mode=L), True
    yield "DiagMPDO N64 D16 K4", lambda: m.DiagMPDO(_spin(64), bond_dim=16, kraus_dim=4, log_mode=L), True
    yield "EPS 2D N36 3x3", lambda: m.EPS(_spin(36), filter_shape=(3, 3), padding="CIRCULAR", log_mode=L), False
    yield "EPDO 2D N36 3x3 K8", lambda: m.EPDO(_spin(36), filter_shape=(3, 3), padding="CIRCULAR", kraus_dim=8, log_mode=L), True
    yield "DeepEPS 2D N64 3x3 D4", lambda: DeepEPS2D(_spin(64)), False
    yield "DeepEPDO+DiagSBDO N36 D4 K2", lambda: DeepEPDOpDiagSBDO(_spin(36)), True
    yield "PEPSOpen N36 D3", lambda: m.PEPSOpen(_spin(36), bond_dim=3, log_mode=L), False
    yield "PEPDOOpen N16 D2 K2", lambda: m.PEPDOOpen(_spin(16), bond_dim=2, kraus_dim=2, log_mode=L), True


def sweep_cases() -> Iterator[Case]:
    """Chain and string-bond models at several bond dimensions."""
    L = True
    for D in (4, 8, 16, 32, 64):
        yield f"MPSOpen N64 D{D}", lambda D=D: m.MPSOpen(_spin(64), bond_dim=D, log_mode=L), False
    for D in (4, 8, 16, 32):
        yield f"MPSPeriodic N64 D{D}", lambda D=D: m.MPSPeriodic(_spin(64), bond_dim=D, log_mode=L), False
        yield f"MPDOOpen N32 D{D} K4", lambda D=D: m.MPDOOpen(_spin(32), bond_dim=D, kraus_dim=4, log_mode=L), True
        yield f"SnakeSBS N64 D{D} S4", lambda D=D: m.SnakeSBS(_spin(64), bond_dim=D, num_strings=4, log_mode=L), False
        yield f"Lines2DSBS N64 D{D}", lambda D=D: m.Lines2DSBS(_spin(64), bond_dim=D, log_mode=L), False
    for D in (4, 8, 16):
        yield f"MPDOPeriodic N16 D{D} K2", lambda D=D: m.MPDOPeriodic(_spin(16), bond_dim=D, kraus_dim=2, log_mode=L), True
    for D in (8, 16, 32, 64):
        yield f"DiagSBS N64 D{D} S2", lambda D=D: m.DiagSBS(_spin(64), num_strings=2, bond_dim=D, log_mode=L), False
    for D in (8, 16, 32):
        yield f"DiagMPDO N64 D{D} K4", lambda D=D: m.DiagMPDO(_spin(64), bond_dim=D, kraus_dim=4, log_mode=L), True


def big_cases() -> Iterator[Case]:
    """Sizes that come close to a 128 GB device at batch 4096 and Jacobian batch 1024."""
    L = True
    yield "MPSOpen N256 D128", lambda: m.MPSOpen(_spin(256), bond_dim=128, log_mode=L), False
    yield "MPSOpen N1024 D64", lambda: m.MPSOpen(_spin(1024), bond_dim=64, log_mode=L), False
    yield "MPSPeriodic N256 D64", lambda: m.MPSPeriodic(_spin(256), bond_dim=64, log_mode=L), False
    yield "MPDOOpen N128 D32 K8", lambda: m.MPDOOpen(_spin(128), bond_dim=32, kraus_dim=8, log_mode=L), True
    yield "MPDOPeriodic N64 D16 K4", lambda: m.MPDOPeriodic(_spin(64), bond_dim=16, kraus_dim=4, log_mode=L), True
    yield "SnakeSBS N256 D64 S8", lambda: m.SnakeSBS(_spin(256), bond_dim=64, num_strings=8, log_mode=L), False
    yield "Lines2DSBS N256 D64", lambda: m.Lines2DSBS(_spin(256), bond_dim=64, log_mode=L), False
    yield "Lifted2DSBS N256 D32", lambda: m.Lifted2DSBS(_spin(256), bond_dim=32, log_mode=L), False
    yield "SnakeSBDO N144 D16 K4 S4", lambda: m.SnakeSBDO(_spin(144), bond_dim=16, kraus_dim=4, num_strings=4, log_mode=L), True
    yield "Lines2DSBDO N144 D16 K4", lambda: m.Lines2DSBDO(_spin(144), bond_dim=16, kraus_dim=4, log_mode=L), True
    yield "DiagSBS N256 D128 S4", lambda: m.DiagSBS(_spin(256), num_strings=4, bond_dim=128, log_mode=L), False
    yield "DiagSBDO N256 D32 K8 S4", lambda: m.DiagSBDO(_spin(256), num_strings=4, bond_dim=32, kraus_dim=8, log_mode=L), True
    yield "DiagMPDO N256 D64 K8", lambda: m.DiagMPDO(_spin(256), bond_dim=64, kraus_dim=8, log_mode=L), True
    yield "EPS 2D N256 4x4", lambda: m.EPS(_spin(256), filter_shape=(4, 4), padding="CIRCULAR", log_mode=L), False
    yield "EPS 2D N1024 4x4", lambda: m.EPS(_spin(1024), filter_shape=(4, 4), padding="CIRCULAR", log_mode=L), False
    yield "EPDO 2D N256 4x4 K8", lambda: m.EPDO(_spin(256), filter_shape=(4, 4), padding="CIRCULAR", kraus_dim=8, log_mode=L), True
    yield "DeepEPS 2D N256 3x3 D8", lambda: DeepEPS2D(_spin(256), bond_dim_out=8), False
    yield "DeepEPS 2D N256 4x4 D8", lambda: DeepEPS2D(_spin(256), bond_dim_out=8, filter=4), False
    yield "DeepEPDO+DiagSBDO N144 D8 K4", lambda: DeepEPDOpDiagSBDO(_spin(144), bond_dim_out=8, kraus_dim=4, num_strings=4, bond_dim=16), True
    yield "PEPSOpen N64 D4", lambda: m.PEPSOpen(_spin(64), bond_dim=4, log_mode=L), False
    yield "PEPSOpen N100 D3", lambda: m.PEPSOpen(_spin(100), bond_dim=3, log_mode=L), False
    yield "PEPDOOpen N36 D3 K3", lambda: m.PEPDOOpen(_spin(36), bond_dim=3, kraus_dim=3, log_mode=L), True


CASES: dict[str, Callable[[], Iterator[Case]]] = {"table": table_cases, "sweep": sweep_cases, "big": big_cases}


def select(cases: Iterator[Case], only: set[str], skip: set[str]) -> Iterator[Case]:
    """Keep the cases whose family (first word) or full name is in ``only`` and not in ``skip``."""
    for name, factory, mixed in cases:
        family = name.split()[0]
        if (only and family not in only and name not in only) or family in skip:
            continue
        yield name, factory, mixed


