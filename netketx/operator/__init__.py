from .hamiltonians import (
    quantum_ising,
    quantum_ising2D,
    heisenberg1D,
    heisenberg2D,
    XY,
    chiral_spin_liquid,
)

from netket.utils import _hide_submodules

_hide_submodules(__name__)
