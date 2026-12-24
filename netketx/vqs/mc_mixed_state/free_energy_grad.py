"""Mixed-state forces on the physical (P) and replica (Q) sample supports.

All objectives use the same normalized energy and log(tr ρⁿ) derivatives.
Keep them complex until after combining the objective-specific weights.
"""

from functools import partial

import jax
import jax.numpy as jnp
from netket import jax as nkjax
from netket.operator import DiscreteJaxOperator
from netket.stats import statistics
from netket.vqs.mc import check_hilbert

from netketx import jax as raw


@jax.jit
def to_grad(force, params):
    # Mixed-state forces already include both contributions to the derivative.
    return jax.tree.map(
        lambda g, w: (g / 2 if jnp.iscomplexobj(w) else g.real).astype(w.dtype),
        force,
        params,
    )


def estimate(state, op, mutable, *, entropy, beta=None, target=None):
    """Energy statistics of ``op`` and the derivative of one objective.

    With ``entropy=False`` it is the complex force of the energy E. Otherwise it is
    the gradient of -Sₙ (``op=None``), of beta * E - Sₙ, or, with a ``target``
    energy, of beta * (E - target)² / 2 - Sₙ.
    """
    if mutable is None:
        mutable = state.mutable
    chunk_size = state.chunk_size_grad
    if chunk_size is None and op is None:
        # The energy treats None as no chunks, the entropy as the size for values.
        chunk_size = state.chunk_size
    p = state.diagonal.samples
    connections = None
    if op is not None:
        check_hilbert(state.diagonal.hilbert, op.hilbert)
        if not isinstance(op, DiscreteJaxOperator):
            # Not traceable: find the connections of all samples before the jit.
            connections = op.get_conn_padded(p.reshape(-1, p.shape[-1]))
            op = None
    order, replicas = state.order, None
    if entropy:
        replicas = state.samples if order == 2 else state.cycle.samples
    energy, result, updates = _force(
        state._apply_fun,
        state.diagonal._apply_fun,
        None if order == 2 else state.cycle._apply_fun,
        state.parameters,
        state.model_state,
        p,
        replicas,
        op,
        connections,
        beta,
        target,
        chunk_size,
        mutable,
        state.raw,
        order,
    )
    if mutable is not False:
        state.model_state = updates
    return energy, result


def _phase_weights(values):
    """Normalized weights exp(i arg) of samples drawn from |exp(values)|.

    The sum is real for a Hermitian kernel; dividing by its real part removes
    the sampled imaginary part.
    """
    phase = jnp.exp(1j * values.imag)
    return phase / phase.sum().real


def _mean_score(apply, params, samples, chunk_size, mutable, is_raw, reweight=False):
    """Mean logarithmic derivative, keeping the original values for ratios."""
    ad = raw if is_raw else nkjax

    def weights(values):
        if reweight:
            return _phase_weights(values)
        return jnp.full(len(samples), 1 / len(samples))

    if mutable is not False:
        values, pull, updates = ad.vjp(
            lambda w: apply(w, samples), params, conjugate=True, has_aux=True
        )
        return values, pull(weights(values))[0], updates
    pull = ad.vjp_chunked(
        apply,
        params,
        samples,
        chunk_size=chunk_size,
        chunk_argnums=1,
        nondiff_argnums=1,
        conjugate=True,
        return_forward=True,
    )
    if reweight:
        # The weights need the values, and the chunked pullback needs the weights.
        values = nkjax.apply_chunked(apply, in_axes=(None, 0), chunk_size=chunk_size)(
            params, samples
        )
        _, (score,) = pull(weights(values))
    else:
        values, (score,) = pull(weights(None))
    return values, score, None


@partial(
    jax.jit,
    static_argnames=(
        "apply",
        "apply_diag",
        "apply_cycle",
        "chunk_size",
        "mutable",
        "is_raw",
        "order",
    ),
)
def _force(
    apply,
    apply_diag,
    apply_cycle,
    params,
    model_state,
    p,
    q,
    op,
    connections,
    beta,
    target,
    chunk_size,
    mutable,
    is_raw,
    order,
):
    chain_shape = p.shape[:-1]
    p = p.reshape(-1, p.shape[-1])
    kwargs = {} if mutable is False else {"mutable": mutable}

    def diagonal(w, x):
        return apply_diag({"params": w, **model_state}, x, **kwargs)

    def kernel(w, pairs):
        return apply({"params": w, **model_state}, pairs, **kwargs)

    denominator, mean_p, updates = _mean_score(
        diagonal, params, p, chunk_size, mutable, is_raw
    )
    energy = None
    if op is not None or connections is not None:

        def numerator(w, s, d, op, connections):
            # A JAX operator holds the connections of one chunk at a time.
            t, h = op.get_conn_padded(s) if connections is None else connections
            # Differentiate only the numerator. In the raw case the cotangent
            # is h/ρ(s,s), even where the connected amplitude is zero.
            pairs = jnp.concatenate(
                (t, jnp.broadcast_to(s[:, None, :], t.shape)), axis=-1
            )
            values = kernel(w, pairs.reshape(-1, pairs.shape[-1]))
            if mutable is not False:
                values, _ = values
            values = values.reshape(h.shape)
            ratio = values / d[:, None] if is_raw else jnp.exp(values - d[:, None])
            return jnp.sum(h * ratio, axis=1)

        # Reduce inside chunks instead of materializing a per-sample Jacobian.
        pull_h = nkjax.vjp_chunked(
            numerator,
            params,
            p,
            denominator,
            op,
            connections,
            chunk_size=chunk_size,
            chunk_argnums=(1, 2) if connections is None else (1, 2, 4),
            nondiff_argnums=(1, 2, 3, 4),
            conjugate=True,
            return_forward=True,
        )
        local, (mean_h,) = pull_h(jnp.full(len(p), 1 / len(p)))
        energy = statistics(local.reshape(chain_shape))
        # tr(ρH)/tr ρ is real for Hermitian H: a sampled imaginary part of
        # the mean is noise and must not enter the trace derivative.
        force = jax.tree.map(lambda h, d: h - energy.mean.real * d, mean_h, mean_p)
        if q is None:
            return energy, force, updates

    q = q.reshape(-1, q.shape[-1])
    # Gradient of log(tr ρⁿ)/(n - 1) = -Sₙ. For n = 2 the pair (s, s') is drawn
    # from |ρ(s, s')|², which is positive, and both factors have the same score.
    if order == 2:
        _, mean_q, updates = _mean_score(kernel, params, q, chunk_size, mutable, is_raw)
        result = jax.tree.map(lambda r, d: 2 * (r - d), mean_q, mean_p)
    else:

        def cycle(w, x):
            return apply_cycle({"params": w, **model_state}, x, **kwargs)

        _, mean_q, updates = _mean_score(
            cycle, params, q, chunk_size, mutable, is_raw, reweight=True
        )
        result = jax.tree.map(
            lambda r, d: (r - order * d) / (order - 1), mean_q, mean_p
        )
    if energy is not None:
        weight = beta if target is None else beta * (energy.mean - target)
        result = jax.tree.map(lambda g, f: g + weight * f, result, force)
    return energy, to_grad(result, params), updates
