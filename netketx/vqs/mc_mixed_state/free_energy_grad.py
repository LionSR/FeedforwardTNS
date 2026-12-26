"""Mixed-state forces on the physical (P) and replica (Q) sample supports.

All observables use the same normalized energy and log(tr ρⁿ) derivatives.
Keep them complex until after combining the observable-specific weights.
"""

from functools import partial

import jax
import jax.numpy as jnp
from netket import jax as nkjax
from netket.operator import DiscreteJaxOperator
from netket.stats import statistics
from netket.vqs.mc import check_hilbert

from netketx import jax as raw
from netketx.models import MPDOOpen
from netketx.models._chain import contract, open_chain_mixed_bonds
from netketx.models.utils import local_indices
from netketx.operator.bonds import bond_matrices


@jax.jit
def to_grad(force, params):
    # Mixed-state forces already include both contributions to the derivative.
    return jax.tree.map(
        lambda g, w: (g / 2 if jnp.iscomplexobj(w) else g.real).astype(w.dtype),
        force,
        params,
    )


def _bond_energy(model, variables, s, d, bonds):
    """sum_t H[s, t] ρ(t, s) / ρ(s, s) in one pass, where ``d`` is the model at (s, s)."""
    labels, _ = local_indices(model.hilbert, s)
    tensors = (model.apply(variables, method=model.chain), bonds)
    values, scale = contract(
        open_chain_mixed_bonds, tensors, labels, log=model.log_mode
    )
    values = values * jnp.exp(scale - d) if model.log_mode else values / d
    return values.astype(jnp.result_type(values, bonds))


def estimate(state, op, mutable, *, entropy, beta=None, target=None):
    """Energy statistics of ``op`` and the derivative of one observable.

    With ``entropy=False`` it is the complex force of the energy E. Otherwise it is
    the gradient of -Sₙ (``op=None``), of beta * E - Sₙ, or, with a ``target``
    energy, of beta * (E - target)² / 2 - Sₙ.
    """
    if mutable is None:
        mutable = state.mutable
    # As in NetKet, the backward pass uses the chunks of the values by default.
    chunk_size = state.chunk_size_grad or state.chunk_size
    p = state.diagonal.samples
    connections = bonds = None
    if op is not None:
        check_hilbert(state.diagonal.hilbert, op.hilbert)
        if isinstance(state.model, MPDOOpen) and state.model.L in (None, p.shape[-1]):
            bonds = bond_matrices(op)
        if bonds is not None:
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
        bonds,
        beta,
        target,
        chunk_size,
        mutable,
        state.raw,
        order,
        None if bonds is None else state.model,
    )
    if mutable is not False:
        state.model_state = updates
    return energy, result


def _mean_score(apply, params, samples, chunk_size, mutable, is_raw):
    """Mean logarithmic derivative, keeping the original values for ratios."""
    ad = raw if is_raw else nkjax
    weights = jnp.full(len(samples), 1 / len(samples))
    if mutable is not False:
        values, pull, updates = ad.vjp(
            lambda w: apply(w, samples), params, conjugate=True, has_aux=True
        )
        return values, pull(weights)[0], updates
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
    values, (score,) = pull(weights)
    return values, score, None


def _phase_mean_score(apply, params, samples, chunk_size, mutable):
    """Mean logarithmic derivative of samples drawn from |exp(values)|.

    The normalized weights are exp(i arg). Their sum is real for a Hermitian
    kernel; dividing by its real part removes the sampled imaginary part.
    """

    def weighted(w, x):
        # The phases are factors of the function and not the cotangent: a chunked
        # pullback takes its cotangent before it has computed any value.
        out = apply(w, x)
        values, updates = (out, None) if mutable is False else out
        # Unit phases stay real: a complex factor would add backward passes.
        if jnp.iscomplexobj(values):
            phase = jax.lax.stop_gradient(jnp.exp(1j * values.imag))
        else:
            phase = jnp.ones_like(values)
        return phase * values, (phase, updates)

    pull = nkjax.vjp_chunked(
        weighted,
        params,
        samples,
        # Updates of mutable collections belong to the whole batch.
        chunk_size=chunk_size if mutable is False else None,
        chunk_argnums=1,
        nondiff_argnums=1,
        conjugate=True,
        has_aux=True,
    )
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
        "model",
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
    bonds,
    beta,
    target,
    chunk_size,
    mutable,
    is_raw,
    order,
    model,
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
    if op is not None or connections is not None or bonds is not None:

        def numerator(w, s, d, op, connections):
            if bonds is not None:
                return _bond_energy(model, {"params": w, **model_state}, s, d, bonds)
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

        mean_q, updates = _phase_mean_score(cycle, params, q, chunk_size, mutable)
        result = jax.tree.map(
            lambda r, d: (r - order * d) / (order - 1), mean_q, mean_p
        )
    if energy is not None:
        weight = beta if target is None else beta * (energy.mean.real - target)
        result = jax.tree.map(lambda g, f: g + weight * f, result, force)
    return energy, to_grad(result, params), updates
