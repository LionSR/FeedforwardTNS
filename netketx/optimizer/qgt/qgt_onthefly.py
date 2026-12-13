from functools import partial

from netket.optimizer import qgt

from .default import _log_state


def QGTOnTheFly(vstate=None, **kwargs):
    """Native QGTOnTheFly with logarithmic derivatives of raw amplitudes."""
    if vstate is None:
        return partial(QGTOnTheFly, **kwargs)
    return qgt.QGTOnTheFly(_log_state(vstate), **kwargs)
