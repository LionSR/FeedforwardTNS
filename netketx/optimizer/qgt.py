"""NetKet metrics for the states of netketx: raw amplitudes and density operators.

Only the differentiable forward function is adapted, never the sampler. For the log
amplitudes of a pure state use netket.optimizer.qgt directly.
"""

from copy import copy
from functools import partial, wraps

import netket as nk
from netket.optimizer import qgt

from netketx.jax import log_apply_fun

__all__ = ["QGTAuto", "QGTJacobianDense", "QGTJacobianPyTree", "QGTOnTheFly"]


class _SampledView:
    def __init__(self, state):
        self._state = state
        self._apply_fun = log_apply_fun(state._apply_fun)

    def __getattr__(self, name):
        # In particular, lazy samples must be drawn and cached on the raw state.
        return getattr(self._state, name)


def _log_state(state):
    if not getattr(state, "raw", True):
        return state  # A density operator that already returns logarithms.
    if isinstance(state, nk.vqs.FullSumState):
        # NetKet dispatches by type here. Keep the original PDF (including any
        # custom weighting) independent of the function used for derivatives.
        view = copy(state)
        view.probability_distribution = state.probability_distribution
        view._apply_fun = log_apply_fun(state._apply_fun)
        return view
    return _SampledView(state)


class QGTAuto(qgt.QGTAuto):
    """Let NetKet choose the raw-amplitude metric for this solver and state."""

    def __call__(self, variational_state, *args, **kwargs):
        return super().__call__(_log_state(variational_state), *args, **kwargs)


def _for_netketx(metric):
    """``metric`` of NetKet with logarithmic derivatives of raw amplitudes.

    ``chunk_size`` defaults to the ``chunk_size_grad`` of a density operator.
    """

    @wraps(metric)
    def build(vstate=None, **kwargs):
        if vstate is None:
            return partial(build, **kwargs)
        if kwargs.get("chunk_size") is None:
            kwargs["chunk_size"] = getattr(vstate, "chunk_size_grad", None)
        return metric(_log_state(vstate), **kwargs)

    return build


QGTJacobianDense = _for_netketx(qgt.QGTJacobianDense)
QGTJacobianPyTree = _for_netketx(qgt.QGTJacobianPyTree)
QGTOnTheFly = _for_netketx(qgt.QGTOnTheFly)
