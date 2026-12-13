from functools import partial

from netket.optimizer import qgt
from netket.optimizer.qgt.qgt_jacobian_dense import (
    convert_tree_to_dense_format as convert_tree_to_dense_format,
)

from .default import _log_state


def QGTJacobianDense(vstate=None, **kwargs):
    """Native QGTJacobianDense with logarithmic derivatives of raw amplitudes."""
    if vstate is None:
        return partial(QGTJacobianDense, **kwargs)
    return qgt.QGTJacobianDense(_log_state(vstate), **kwargs)
