"""Logarithmic derivatives for legacy models returning raw amplitudes.

New models already return log amplitudes and use netket.jax directly. These
adapters preserve the raw forward value but differentiate log ψ (dψ/ψ).
The logarithmic derivative is defined only away from nodes.
"""

from functools import partial
from math import sqrt

import jax
import jax.numpy as jnp
from jax.tree_util import Partial
from netket import jax as nkjax
from netket.jax import HashablePartial
from netket.jax import jacobian_default_mode as jacobian_default_mode


def _log_value(value):
    # Signed real models need d log |ψ|, not log of a negative number.
    return jnp.log(value) if jnp.iscomplexobj(value) else jnp.log(jnp.abs(value))


def _pull_log(pull, value, cotangent):
    return pull(cotangent / value)


def vjp(fun, *primals, has_aux=False, conjugate=False):
    """Return raw ψ and the pullback of log ψ, including real-to-complex models."""
    value, pull, *aux = nkjax.vjp(fun, *primals, conjugate=conjugate, has_aux=has_aux)

    return value, Partial(_pull_log, pull, value), *aux


def _log_apply(fun, *args):
    return _log_value(fun(*args))


def log_apply_fun(apply_fun):
    """Adapt a raw amplitude for NetKet AD, with a stable JIT cache key."""
    return HashablePartial(_log_apply, apply_fun)


def _log_with_value(fun, *args):
    value = fun(*args)
    return _log_value(value), value


def vjp_chunked(fun, *primals, return_forward=False, has_aux=False, **kwargs):
    """Let NetKet schedule and reduce chunks; keep raw values only on request."""
    if has_aux:
        raise NotImplementedError(
            "Raw chunked models do not support mutable collections."
        )
    fn = _log_with_value if return_forward else _log_apply
    pull = nkjax.vjp_chunked(
        HashablePartial(fn, fun), *primals, has_aux=return_forward, **kwargs
    )
    if not return_forward:
        return pull

    return Partial(_pull_with_value, pull)


def _pull_with_value(pull, cotangent):
    gradients, value = pull(cotangent)
    return value, gradients


@partial(
    jax.jit, static_argnames=("apply_fun", "mode", "chunk_size", "center", "dense")
)
def jacobian(
    apply_fun,
    params,
    samples,
    model_state=None,
    *,
    mode,
    pdf=None,
    chunk_size=None,
    center=False,
    dense=False,
):
    """Use NetKet's Jacobian, retaining the legacy QGT square-root weighting."""
    jac = nkjax.jacobian(
        log_apply_fun(apply_fun),
        params,
        samples,
        model_state,
        mode=mode,
        pdf=pdf,
        chunk_size=chunk_size,
        center=center,
        dense=dense,
    )
    if pdf is not None:
        weight = jnp.sqrt(pdf)
        return jax.tree.map(
            lambda x: x * jax.lax.broadcast_in_dim(weight, x.shape, (0,)), jac
        )
    if center:
        return jax.tree.map(lambda x: x / sqrt(len(samples)), jac)
    return jac
