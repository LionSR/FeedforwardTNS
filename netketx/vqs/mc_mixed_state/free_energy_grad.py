"""Rényi-2 force from diagonal P and doubled Q samples of a log kernel."""

from functools import partial

import jax
import jax.numpy as jnp
from netket import jax as nkjax
from netket.operator import DiscreteOperator
from netket.stats import statistics

from .state import MCMixedState, free_energy_and_grad


@free_energy_and_grad.dispatch
def _estimate(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    beta: float | int,
    chunk_size: int | None,
    *,
    mutable,
):
    p = vstate.diagonal.samples
    q = vstate.samples
    connected, elements = operator.get_conn_padded(p.reshape(-1, p.shape[-1]))
    energy, grad, updates = _force(
        vstate._apply_fun,
        vstate.diagonal._apply_fun,
        vstate.parameters,
        vstate.model_state,
        p,
        q,
        connected,
        elements,
        beta,
        chunk_size,
        mutable,
    )
    if mutable is not False:
        vstate.model_state = updates
    return energy, grad


@partial(jax.jit, static_argnames=("apply", "apply_diag", "chunk_size", "mutable"))
def _force(
    apply,
    apply_diag,
    params,
    model_state,
    p,
    q,
    connected,
    elements,
    beta,
    chunk_size,
    mutable,
):
    chain_shape = p.shape[:-1]
    p = p.reshape(-1, p.shape[-1])
    q = q.reshape(-1, q.shape[-1])
    has_aux = mutable is not False

    def diagonal(w):
        return apply_diag({"params": w, **model_state}, p, mutable=mutable)

    def log_r(w, pairs):
        return apply({"params": w, **model_state}, pairs, mutable=mutable)

    log_p, pull_p, *_ = nkjax.vjp(diagonal, params, conjugate=True, has_aux=has_aux)
    p_weights = jnp.full(len(p), 1 / len(p))
    mean_p = pull_p(p_weights)[0]

    def numerator(w, s, t, h, denominator):
        # Differentiate only the numerator: P already supplies the sampling
        # weight. The derivative of the global trace is subtracted below.
        pairs = jnp.concatenate((t, jnp.broadcast_to(s[:, None, :], t.shape)), axis=-1)
        values = log_r(w, pairs.reshape(-1, pairs.shape[-1]))
        if has_aux:
            values, _ = values
        return jnp.sum(
            h * jnp.exp(values.reshape(h.shape) - denominator[:, None]), axis=1
        )

    # Reduce the cotangents inside each chunk, never a [samples, parameters] Jacobian.
    pull_h = nkjax.vjp_chunked(
        numerator,
        params,
        p,
        connected,
        elements,
        log_p,
        chunk_size=chunk_size,
        chunk_argnums=(1, 2, 3, 4),
        nondiff_argnums=(1, 2, 3, 4),
        conjugate=True,
        return_forward=True,
    )
    local, (mean_h,) = pull_h(p_weights)
    energy = statistics(local.reshape(chain_shape))
    pull_q = nkjax.vjp_chunked(
        log_r,
        params,
        q,
        chunk_size=chunk_size,
        chunk_argnums=1,
        nondiff_argnums=1,
        conjugate=True,
        has_aux=has_aux,
    )
    result = pull_q(jnp.full(len(q), 1 / len(q)))
    (mean_q,), updates = result if has_aux else (result, None)

    def combine(h, d, r, target):
        g = beta * (h - energy.mean * d) + 2 * (r - d)
        return (g / 2 if jnp.iscomplexobj(target) else g.real).astype(target.dtype)

    return energy, jax.tree.map(combine, mean_h, mean_p, mean_q, params), updates
