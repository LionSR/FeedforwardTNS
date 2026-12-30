"""Mixed-state forces on the physical (P) and replica (Q) sample supports.

All observables use the same normalized energy and log(tr ρⁿ) derivatives.
The observable-specific weights are real, so a gradient of real parameters keeps only
the real parts from the start. Otherwise the derivatives stay complex until after
they are combined.
"""

from functools import partial

import jax
import jax.numpy as jnp
from netket import jax as nkjax
from netket.operator import DiscreteJaxOperator
from netket.stats import statistics
from netket.vqs.mc import check_hilbert

from netketx import jax as raw

from .connected import local_rule


@jax.jit
def to_grad(force, params):
    # Mixed-state forces already include both contributions to the derivative.
    return jax.tree.map(
        lambda g, w: (g / 2 if jnp.iscomplexobj(w) else g.real).astype(w.dtype),
        force,
        params,
    )


def estimate(state, op, mutable, *, entropy=False, beta=None, target=None, force=False):
    """Energy statistics of ``op`` and the derivative of one observable.

    With ``entropy=False`` it is the gradient of the energy E, or its complex force
    with ``force=True``. Otherwise it is the gradient of -Sₙ (``op=None``), of
    beta * E - Sₙ, or, with a ``target`` energy, of beta * (E - target)² / 2 - Sₙ.
    """
    if mutable is None:
        mutable = state.mutable
    # As in NetKet, the backward pass uses the chunks of the values by default.
    chunk_size = state.chunk_size_grad or state.chunk_size
    p = state.diagonal.samples
    connections = kernel = args = None
    if op is not None:
        check_hilbert(state.diagonal.hilbert, op.hilbert)
        if (rule := local_rule(state.model, op)) is not None:
            kernel, args = rule
            op = None
        elif not isinstance(op, DiscreteJaxOperator):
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
        args,
        beta,
        target,
        chunk_size,
        mutable,
        state.raw,
        order,
        kernel,
        force,
    )
    if mutable is not False:
        state.model_state = updates
    return energy, result


def _pullback(fun, params, *args, real, chunk_size, chunk_argnums=1):
    """Pullback of ``fun(params, *args)``, which returns its output and auxiliary data.

    With ``real`` only the real part of the output is differentiated. That is all a
    gradient with respect to real parameters needs, and NetKet makes separate backward
    passes for the two parts of a complex output.
    """

    def output(w, *args):
        out, aux = fun(w, *args)
        return (out.real if real else out), aux

    return nkjax.vjp_chunked(
        output,
        params,
        *args,
        chunk_size=chunk_size,
        chunk_argnums=chunk_argnums,
        nondiff_argnums=tuple(range(1, len(args) + 1)),
        conjugate=True,
        has_aux=True,
    )


def _mean_score(
    apply, params, samples, chunk_size, mutable, is_raw, real, weights=None
):
    """Mean logarithmic derivative, keeping the original values for ratios.

    ``weights`` multiply the derivatives of the samples.
    """

    def log_amplitude(w, x):
        out = apply(w, x)
        values, updates = (out, None) if mutable is False else out
        return raw.log_value(values) if is_raw else values, (values, updates)

    # Updates of mutable collections belong to the whole batch.
    chunk_size = chunk_size if mutable is False else None
    pull = _pullback(log_amplitude, params, samples, real=real, chunk_size=chunk_size)
    if weights is None:
        weights = jnp.ones(len(samples))
    (score,), (values, updates) = pull(weights / len(samples))
    return values, score, updates


def _phase_mean_score(apply, params, samples, chunk_size, mutable, real):
    """Mean logarithmic derivative of samples drawn from |exp(values)|.

    The normalized weights are exp(i arg). Their sum is real for a Hermitian
    kernel; dividing by its real part removes the sampled imaginary part.
    """

    def weighted(w, x):
        # The phases are factors of the function and not the cotangent: a chunked
        # pullback takes its cotangent before it has computed any value.
        out = apply(w, x)
        values, updates = (out, None) if mutable is False else out
        phase = jax.lax.stop_gradient(jnp.exp(1j * values.imag))
        return phase * values, (phase, updates)

    chunk_size = chunk_size if mutable is False else None
    pull = _pullback(weighted, params, samples, real=real, chunk_size=chunk_size)
    (score,), (phase, updates) = pull(jnp.ones(len(samples)))
    norm = phase.sum().real
    return jax.tree.map(lambda g: g / norm, score), updates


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
        "sum_connected",
        "return_force",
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
    args,
    beta,
    target,
    chunk_size,
    mutable,
    is_raw,
    order,
    sum_connected,
    return_force,
):
    # The gradient of real parameters needs the real part of the force only.
    real = not (return_force or nkjax.tree_leaf_iscomplex(params))
    chain_shape = p.shape[:-1]
    p = p.reshape(-1, p.shape[-1])
    kwargs = {} if mutable is False else {"mutable": mutable}

    def diagonal(w, x):
        return apply_diag({"params": w, **model_state}, x, **kwargs)

    def kernel(w, pairs):
        return apply({"params": w, **model_state}, pairs, **kwargs)

    def score(function, samples, weights=None):
        return _mean_score(
            function, params, samples, chunk_size, mutable, is_raw, real, weights
        )

    # The result is weight * dE - dSₙ. The derivatives of log ρ(s, s) in both terms are
    # those of the trace, and take one backward pass.
    trace = 0 if q is None else -order / (order - 1)
    weight, energy, force = 1, None, None

    def weight_of(energy):
        if beta is None:
            return 1
        return beta if target is None else beta * (energy.mean.real - target)

    if sum_connected is not None:

        def estimator(w, s, args):
            local = sum_connected({"params": w, **model_state}, s, args)
            if not is_raw:
                local = local.astype(nkjax.dtype_complex(local.dtype))
            return local, local

        pull = _pullback(estimator, params, p, args, real=real, chunk_size=chunk_size)
        (force,), local = pull(jnp.full(len(p), 1 / len(p)))
        energy = statistics(local.reshape(chain_shape))
        weight = weight_of(energy)
        # The estimators were differentiated with their denominators ρ(s, s). The
        # derivative of tr(ρH)/tr ρ needs (local - E) d log ρ(s, s) in addition.
        excess = local - energy.mean.real
        weights = trace + weight * (excess.real if real else excess)
        _, mean_p, updates = score(diagonal, p, weights)
    else:
        denominator, mean_p, updates = score(diagonal, p)
        if not (op is None and connections is None):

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
                local = jnp.sum(h * ratio, axis=1)
                return local, local

            # Reduce inside chunks instead of materializing a per-sample Jacobian.
            pull = _pullback(
                numerator,
                params,
                p,
                denominator,
                op,
                connections,
                real=real,
                chunk_size=chunk_size,
                chunk_argnums=(1, 2) if connections is None else (1, 2, 4),
            )
            (force,), local = pull(jnp.full(len(p), 1 / len(p)))
            energy = statistics(local.reshape(chain_shape))
            weight = weight_of(energy)
            # tr(ρH)/tr ρ is real for Hermitian H: a sampled imaginary part of
            # the mean is noise and must not enter the trace derivative.
            trace = trace - weight * energy.mean.real
        mean_p = jax.tree.map(lambda d: trace * d, mean_p)

    result = mean_p
    if energy is not None:
        result = jax.tree.map(lambda f, d: weight * f + d, force, mean_p)
    if q is not None:
        q = q.reshape(-1, q.shape[-1])
        # Gradient of log(tr ρⁿ)/(n - 1) = -Sₙ. For n = 2 the pair (s, s') is drawn
        # from |ρ(s, s')|², which is positive, and both factors have the same score.
        if order == 2:
            factor = 2
            _, mean_q, updates = score(kernel, q)
        else:

            def cycle(w, x):
                return apply_cycle({"params": w, **model_state}, x, **kwargs)

            factor = 1 / (order - 1)
            mean_q, updates = _phase_mean_score(
                cycle, params, q, chunk_size, mutable, real
            )
        result = jax.tree.map(lambda d, r: d + factor * r, result, mean_q)
    return energy, result if return_force else to_grad(result, params), updates
