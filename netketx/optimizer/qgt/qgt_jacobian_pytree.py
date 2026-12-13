from functools import partial

from netket.optimizer import qgt

from .default import _log_state


def QGTJacobianPyTree(vstate=None, **kwargs):
    """Native QGTJacobianPyTree with logarithmic derivatives of raw amplitudes."""
    if vstate is None:
        return partial(QGTJacobianPyTree, **kwargs)
    return qgt.QGTJacobianPyTree(_log_state(vstate), **kwargs)
