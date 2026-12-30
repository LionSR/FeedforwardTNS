"""Benchmark cases as plain data: an ansatz of the experiment catalogue on a lattice.

A case is a name with the fields of a ``netketx.experiment`` ansatz and problem, so
this module imports nothing: the process that isolates cases never starts JAX.
"""


def case(family: str, L: int, dim: int = 1, *, pbc: bool = False, **fields):
    lattice = "x".join([str(L)] * dim) + (" pbc" if pbc else "")
    name = " ".join([family, lattice, *(f"{k}={v}" for k, v in fields.items())])
    problem = dict(type="Ising", L=L, dim=dim, pbc=pbc)
    return name, (dict(type=family, **fields), problem)


TABLE = dict(
    [
        case("MPS", 64, bond_dim=16),
        case("MPS", 64, pbc=True, bond_dim=16),
        case("DiagMPS", 64, bond_dim=16),
        case("SnakeSBS", 8, 2, bond_dim=8, strings=4),
        case("LinesSBS", 8, 2, bond_dim=8),
        case("LiftedSBS", 8, 2, bond_dim=8),
        case("DiagSBS", 8, 2, bond_dim=16, strings=2),
        case("BackflowSBS", 8, 2, bond_dim=8, encoder="graph"),
        case("PEPS", 6, 2, bond_dim=3),
        case("EPS", 6, 2, pbc=True, width=3),
        case("DeepEPS", 8, 2, features=4),
        case("RBM", 8, 2),
        case("Jastrow", 8, 2),
        case("EPSxRBM", 6, 2),
        case("MPDO", 32, bond_dim=8, kraus_dim=4),
        case("MPDO", 16, pbc=True, bond_dim=6),
        case("DiagMPDO", 64, bond_dim=16, kraus_dim=4),
        case("SnakeSBDO", 6, 2, bond_dim=6, strings=2),
        case("LinesSBDO", 6, 2, bond_dim=6),
        case("LiftedSBDO", 6, 2, bond_dim=6),
        case("DiagSBDO", 8, 2, bond_dim=8, kraus_dim=4, strings=2),
        case("BackflowSBDO", 6, 2, bond_dim=6, encoder="graph"),
        case("PEPDO", 4, 2, bond_dim=2),
        case("EPDO", 6, 2, pbc=True, width=3, kraus_dim=8),
        case("NDM", 6, 2),
        case("DeepEPDO", 6, 2, bond_dim=4),
        case("EPDOxNDM", 6, 2),
    ]
)
"""One representative size per family of the catalogue."""

SWEEP = dict(
    [
        *(case("MPS", 64, bond_dim=D) for D in (4, 8, 16, 32, 64)),
        *(case("MPS", 64, pbc=True, bond_dim=D) for D in (4, 8, 16, 32)),
        *(case("MPDO", 32, bond_dim=D, kraus_dim=4) for D in (4, 8, 16, 32)),
        *(case("MPDO", 16, pbc=True, bond_dim=D) for D in (4, 8, 16)),
        *(case("SnakeSBS", 8, 2, bond_dim=D, strings=4) for D in (4, 8, 16, 32)),
        *(case("LinesSBS", 8, 2, bond_dim=D) for D in (4, 8, 16, 32)),
        *(case("DiagSBS", 8, 2, bond_dim=D, strings=2) for D in (8, 16, 32, 64)),
        *(case("DiagMPDO", 64, bond_dim=D, kraus_dim=4) for D in (8, 16, 32)),
        *(case("BackflowSBDO", 6, 2, bond_dim=D, encoder="graph") for D in (2, 4, 8)),
    ]
)
"""Chain and string-bond families over the bond dimension."""

BIG = dict(
    [
        case("MPS", 256, bond_dim=128),
        case("MPS", 1024, bond_dim=64),
        case("MPS", 256, pbc=True, bond_dim=64),
        case("MPDO", 128, bond_dim=32, kraus_dim=8),
        case("MPDO", 64, pbc=True, bond_dim=16, kraus_dim=4),
        case("SnakeSBS", 16, 2, bond_dim=64, strings=8),
        case("LinesSBS", 16, 2, bond_dim=64),
        case("LiftedSBS", 16, 2, bond_dim=32),
        case("SnakeSBDO", 12, 2, bond_dim=16, kraus_dim=4, strings=4),
        case("LinesSBDO", 12, 2, bond_dim=16, kraus_dim=4),
        case("DiagSBS", 16, 2, bond_dim=128, strings=4),
        case("DiagSBDO", 16, 2, bond_dim=32, kraus_dim=8, strings=4),
        case("DiagMPDO", 256, bond_dim=64, kraus_dim=8),
        case("EPS", 16, 2, pbc=True, width=4),
        case("EPS", 32, 2, pbc=True, width=4),
        case("EPDO", 16, 2, pbc=True, width=4, kraus_dim=8),
        case("BackflowSBS", 16, 2, bond_dim=16, encoder="graph"),
        case("BackflowSBDO", 10, 2, bond_dim=8, encoder="graph"),
        case("PEPS", 8, 2, bond_dim=4),
        case("PEPS", 10, 2, bond_dim=3),
        case("PEPDO", 6, 2, bond_dim=3, kraus_dim=3),
    ]
)
"""Sizes that approach a 128 GB device at batch 4096 and Jacobian batch 1024."""

CASES = dict(table=TABLE, sweep=SWEEP, big=BIG)


def select(cases: dict, only: tuple[str, ...] = (), skip: tuple[str, ...] = ()) -> dict:
    """The cases whose family or full name is in ``only`` (if given) and not in ``skip``."""
    keep = lambda name: {name, name.split()[0]}
    return {
        name: case
        for name, case in cases.items()
        if (not only or keep(name) & set(only)) and not keep(name) & set(skip)
    }
