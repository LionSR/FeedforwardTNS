"""Adapt only the differentiable forward function, never the sampler."""

from copy import copy

import netket as nk

from netketx.jax import log_apply_fun


class _SampledView:
    def __init__(self, state):
        self._state = state
        self._apply_fun = log_apply_fun(state._apply_fun)

    def __getattr__(self, name):
        # In particular, lazy samples must be drawn and cached on the raw state.
        return getattr(self._state, name)


def _log_state(state):
    if isinstance(state, nk.vqs.FullSumState):
        # NetKet dispatches by type here. Keep the original PDF (including any
        # custom weighting) independent of the function used for derivatives.
        view = copy(state)
        view.probability_distribution = state.probability_distribution
        view._apply_fun = log_apply_fun(state._apply_fun)
        return view
    return _SampledView(state)


class QGTAuto(nk.optimizer.qgt.QGTAuto):
    """Let NetKet choose the raw-amplitude metric for this solver and state."""

    def __call__(self, variational_state, *args, **kwargs):
        return super().__call__(_log_state(variational_state), *args, **kwargs)
