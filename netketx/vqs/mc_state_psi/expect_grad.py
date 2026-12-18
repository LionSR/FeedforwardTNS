"""Raw probability score for squared and experimental non-Hermitian costs."""

from functools import partial

import jax
import jax.numpy as jnp
from netket import config
from netket import jax as nkjax
from netket.operator import AbstractOperator, Squared
from netket.vqs.mc import get_local_kernel, get_local_kernel_arguments
from netket.vqs.mc.mc_state.expect_grad import expect_and_grad_nonhermitian

from .state import MCStatePsi


@expect_and_grad_nonhermitian.dispatch
def _nonhermitian(
    state: MCStatePsi, op: AbstractOperator, chunk_size: None, *, mutable=False
):
    if not isinstance(op, Squared) and not config.netket_experimental:
        raise RuntimeError("Non-Hermitian gradients require NETKET_EXPERIMENTAL=1.")
    if mutable is not False:
        raise NotImplementedError("Non-Hermitian gradients require an immutable model.")
    samples, args = get_local_kernel_arguments(state, op)
    return _gradient(
        get_local_kernel(state, op),
        state._apply_fun,
        state.sampler.machine_pow,
        state.parameters,
        state.model_state,
        samples,
        args,
    )


@partial(jax.jit, static_argnames=("kernel", "apply"))
def _gradient(kernel, apply, power, params, model_state, samples, args):
    def psi(w, x):
        return apply({"params": w, **model_state}, x)

    def log_pdf(w, x):
        return power * jnp.log(jnp.abs(psi(w, x)))

    def objective(w):
        return nkjax.expect(
            log_pdf,
            partial(kernel, psi),
            w,
            samples.reshape(-1, samples.shape[-1]),
            args,
            n_chains=samples.shape[0],
        )

    mean, pull, stats = nkjax.vjp(objective, params, has_aux=True, conjugate=True)
    gradient = pull(jnp.ones_like(mean))[0]
    return stats, jax.tree.map(
        lambda g, w: g / 2 if jnp.iscomplexobj(w) else g, gradient, params
    )
