import jax
import jax.numpy as jnp
from jax import tree_map
from functools import partial

import numpy as np

from netket.vqs import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean


def entropy_grad(vstate: MCMixedState):
    """
    Computes the gradient of the entropy of the variational state
    """
    logpsi = lambda w, σ: vstate._apply_fun({"params": w}, σ)
    logpsi_diag = lambda w, σ: vstate.diagonal._apply_fun({"params": w}, σ)

    # The first term of the log purity gradient:
    σσp = vstate.samples
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))
    n_samples = σσp.shape[0] * mpi.n_nodes

    _, vjp_fun = nkjax.vjp(
        lambda w: vstate._apply_fun({"params": w}, σσp),
        vstate.parameters,
        conjugate=True,
    )

    der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]
    # der_logs_ave = vjp_fun(jnp.ones_like(_).real / n_samples)[0]

    der_logs_ave = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_logs_ave,
        vstate.parameters,
    )

    # The second part of the log purity gradient:
    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    n_samples_diag = σ.shape[0] * mpi.n_nodes

    _, vjp_fun_diag = nkjax.vjp(
        lambda w: vstate.diagonal._apply_fun({"params": w}, σ),
        vstate.parameters,
        conjugate=True,
    )
    # der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_) / n_samples_diag)[0]

    der_logs_diag_ave = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    ## add two terms together
    grads = tree_map(lambda x, y: 2 * (x - y), der_logs_ave, der_logs_diag_ave)

    grads = jax.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        grads,
        vstate.parameters,
    )

    return jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads)


def entropy_grad1(vstate: MCMixedState):

    logpsi = lambda w, σ: vstate._apply_fun({"params": w}, σ)
    logpsi_diag = lambda w, σ: vstate.diagonal._apply_fun({"params": w}, σ)

    # The first term of the log purity gradient:
    σσp = vstate.samples
    σσp_shape = σσp.shape
    if jnp.ndim(σσp) != 2:
        σσp = σσp.reshape((-1, σσp_shape[-1]))
    n_samples = σσp.shape[0] * mpi.n_nodes

    _, vjp_fun = nkjax.vjp(
        lambda w: vstate._apply_fun({"params": w}, σσp),
        vstate.parameters,
        conjugate=False,
    )

    # der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]
    der_logs_ave = vjp_fun(jnp.ones_like(_).real / n_samples)[0]

    der_logs_ave = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_logs_ave,
        vstate.parameters,
    )

    # The second part of the log purity gradient:
    σ = vstate.diagonal.samples
    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))

    n_samples_diag = σ.shape[0] * mpi.n_nodes

    _, vjp_fun_diag = nkjax.vjp(
        lambda w: vstate.diagonal._apply_fun({"params": w}, σ),
        vstate.parameters,
        # conjugate=True
        conjugate=False,
    )
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]

    der_logs_diag_ave = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    ## add two terms together
    grads = tree_map(lambda x, y: 2 * (x - y), der_logs_ave, der_logs_diag_ave)
    # grads = tree_map(lambda x, y: x+jnp.conj(x)-2*y, der_logs_ave, der_logs_diag_ave) # for real

    grads = jax.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        grads,
        vstate.parameters,
    )

    # return grads
    return jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads)
