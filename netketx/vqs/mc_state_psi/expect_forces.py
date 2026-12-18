"""Raw models need dψ/ψ, not the native derivative of the model output."""

from functools import partial

import jax
import jax.numpy as jnp
from netket.operator import AbstractOperator
from netket.vqs import expect_and_forces
from netket.vqs.mc import local_estimators

from netketx import jax as raw

from .state import MCStatePsi


@expect_and_forces.dispatch(precedence=1)
def _forces(
    state: MCStatePsi, op: AbstractOperator, chunk_size: int | None, *, mutable=False
):
    local = local_estimators(state, op, chunk_size)
    stats = local.to_stats()
    weights = jnp.conj(local.data - stats.mean) / local.data.size
    forces, updates = _pullback(
        state._apply_fun,
        state.parameters,
        state.model_state,
        state.samples,
        weights.reshape(-1),
        chunk_size,
        mutable,
    )
    if mutable is not False:
        state.model_state = updates
    return stats, forces


@partial(jax.jit, static_argnames=("apply", "chunk_size", "mutable"))
def _pullback(apply, params, model_state, samples, weights, chunk_size, mutable):
    x = samples.reshape(-1, samples.shape[-1])

    def psi(w, x):
        return apply(
            {"params": w, **model_state},
            x,
            **({} if mutable is False else {"mutable": mutable}),
        )

    if mutable is not False:
        if chunk_size is not None:
            raise NotImplementedError(
                "Chunked raw models cannot update mutable collections."
            )
        _, pull, updates = raw.vjp(
            lambda w: psi(w, x), params, conjugate=True, has_aux=True
        )
        return pull(weights)[0], updates
    pull = raw.vjp_chunked(
        psi,
        params,
        x,
        chunk_size=chunk_size,
        chunk_argnums=1,
        nondiff_argnums=1,
        conjugate=True,
    )
    return pull(weights)[0], None
