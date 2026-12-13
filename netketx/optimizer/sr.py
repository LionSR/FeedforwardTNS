"""Native NetKet SR with a raw-amplitude default metric."""

import jax
import netket as nk

from .qgt import QGTAuto


class SR(nk.optimizer.SR, mutable=True):
    """Use dψ/ψ by default; pass explicit QGT constructors through unchanged.

    Use netket.optimizer.SR directly for models returning log amplitudes.
    """

    def __init__(self, qgt=None, solver=jax.scipy.sparse.linalg.cg, **kwargs):
        if qgt is None:
            qgt = QGTAuto(solver)
        super().__init__(qgt, solver, **kwargs)
