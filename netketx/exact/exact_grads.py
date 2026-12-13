"""Legacy mixed-state gradients. Differentiate the normalized objective once."""

import jax
import jax.numpy as jnp
import numpy as np
from netket.operator import DiscreteOperator
from netket.vqs import MCMixedState


def _pairs(σp, σ):
    return jnp.concatenate((σp, jnp.broadcast_to(σ, σp.shape)), axis=-1)


def local_values_op_op_cost_exact(logpsi, pars, σ, σp, mel):
    """Unnormalized connected terms for a log kernel."""
    return mel * jnp.exp(logpsi(pars, _pairs(σp, σ)))


def _differentiate(vstate, diagonal, connected, replicas, cost):
    from netketx.vqs import MCMixedStateRho

    raw = isinstance(vstate, MCMixedStateRho)

    def objective(params):
        variables = {**vstate.model_state, "params": params}

        def kernel(samples):
            value = vstate._apply_fun(variables, samples)
            return value if raw else jnp.exp(value)

        trace = kernel(diagonal).sum()
        energy = 0.0
        if connected is not None:
            pairs, mels = connected
            energy = jnp.sum(mels * jax.vmap(kernel)(pairs)) / trace
        loss = cost(jnp.real(energy))
        if replicas is not None:
            rho = kernel(replicas) / trace
            loss = loss + jnp.log(jnp.vdot(rho, rho).real)
        return loss, energy

    # JAX returns d/dx - i d/dy; the legacy complex API uses d/dz*.
    grad, energy = jax.grad(objective, has_aux=True)(vstate.parameters)
    grad = jax.tree.map(lambda g: g.conj() / 2 if jnp.iscomplexobj(g) else g, grad)
    return energy, grad


def _gradient(vstate, operator, cost, *, include_entropy=True):
    σ = vstate.diagonal.hilbert.all_states()
    connected = None
    if operator is not None:
        σp, mels = operator.get_conn_padded(np.asarray(σ))
        connected = _pairs(σp, σ[:, None, :]), mels
    replicas = vstate.hilbert.all_states() if include_entropy else None
    return _differentiate(vstate, _pairs(σ, σ), connected, replicas, cost)


def expect_and_grad(vstate: MCMixedState, Ô: DiscreteOperator):
    """Return the expectation and its gradient for a Hermitian observable."""
    return _gradient(vstate, Ô, lambda energy: energy, include_entropy=False)


def entropy_grad(vstate: MCMixedState):
    """Gradient of negative Rényi-2 entropy, for entropy maximization."""
    return _gradient(vstate, None, lambda _: 0.0)[1]


def free_energy_and_grad(vstate: MCMixedState, Ô: DiscreteOperator, beta):
    """Return energy and the gradient of beta times energy minus entropy."""
    return _gradient(vstate, Ô, lambda energy: beta * energy)


def finite_energy_and_grad(vstate: MCMixedState, Ô: DiscreteOperator, lamda, E):
    """Return energy and the gradient of the penalized objective."""
    return _gradient(vstate, Ô, lambda energy: 0.5 * lamda**2 * (energy - E) ** 2)
