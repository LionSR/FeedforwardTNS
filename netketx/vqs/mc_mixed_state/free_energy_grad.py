import jax
import jax.numpy as jnp
from jax import tree_map
from functools import partial
from typing import Union

import numpy as np

from netket.vqs import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean


def local_values_op_op_cost(logpsi, pars, σ, σp, mel):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    σ_σ = jnp.hstack((σ, σ))
    return mel * jnp.exp(logpsi(pars, σ_σp) - logpsi(pars, σ_σ))


# Mixed state, Hermitian operator, Renyi free energy
def free_energy_and_grad(vstate: MCMixedState, Ô: DiscreteOperator, beta: Union[float, int]):
    """
    Computes the gradient of the free energy of the variational state
    """
    logpsi = lambda w, σ: vstate._apply_fun({"params": w}, σ)
    logpsi_diag = lambda w, σ: vstate.diagonal._apply_fun({"params": w}, σ)

    local_values_vmap = jax.vmap(
        partial(local_values_op_op_cost, logpsi),
        in_axes=(None, 0, 0, 0),
        out_axes=0,
    )

    σ = vstate.diagonal.samples
    σp, mels = Ô.get_conn_padded(np.asarray(σ.reshape((-1, σ.shape[-1]))))

    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    O_locs = local_values_vmap(vstate.parameters, σ, σp, mels)
    O_locs_sum = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_locs_sum)

    # The first part of the energy gradient: compute the vjp.
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(
        σp, σ
    )

    O_locs = O_locs.reshape(-1)  # added
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))  # added

    _, vjp_fun = nkjax.vjp(
        lambda w: vstate._apply_fun({"params": w}, σ_σp),
        vstate.parameters,
        conjugate=True,
    )

    # der_loc_vals = vjp_fun(jnp.conj(O_locs) / n_samples_diag)[0]
    der_loc_vals = vjp_fun(O_locs / n_samples_diag)[0]
    der_loc_vals = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_loc_vals,
        vstate.parameters,
    )

    # The second part of the energy gradient
    _, vjp_fun_diag = nkjax.vjp(
        lambda w: vstate.diagonal._apply_fun({"params": w}, σ),
        vstate.parameters,
        conjugate=True,
    )

    # der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_) / n_samples_diag)[0]
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]
    der_logs_diag_ave = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    # the first part of the purity gradient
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

    # der_logs_ave = vjp_fun(jnp.ones_like(_).real / n_samples)[0]
    der_logs_ave = vjp_fun(jnp.ones_like(_) / n_samples)[0]

    der_logs_ave = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_logs_ave,
        vstate.parameters,
    )

    ## add two parts (energy, entropy) together
    grads = tree_map(
        lambda x, y, z: beta * (x - Ō.mean.real * y) + 2 * (z - y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    grads = jax.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        grads,
        vstate.parameters,
    )

    # if real
    # grads = jax.tree_map(
    #     lambda x, target: (x if jnp.iscomplexobj(target) else (x.real).astype(jnp.complex128)),
    #     grads,
    #     vstate.parameters)

    # if real
    # grads = jax.tree_map(
    #     lambda x: (x.real).astype(
    #     x.dtype),
    #     grads)

    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads)


# Mixed state, Hermitian operator, Renyi free energy
def free_energy_and_grad1(vstate: MCMixedState, Ô: DiscreteOperator, beta: Union[float, int]):

    logpsi = lambda w, σ: vstate._apply_fun({"params": w}, σ)
    logpsi_diag = lambda w, σ: vstate.diagonal._apply_fun({"params": w}, σ)

    local_values_vmap = jax.vmap(
        partial(local_values_op_op_cost, logpsi),
        in_axes=(None, 0, 0, 0),
        out_axes=0,
    )

    σ = vstate.diagonal.samples
    σp, mels = Ô.get_conn_padded(np.asarray(σ.reshape((-1, σ.shape[-1]))))

    σ_shape = σ.shape
    if jnp.ndim(σ) != 2:
        σ = σ.reshape((-1, σ_shape[-1]))
    n_samples_diag = σ.shape[0] * mpi.n_nodes

    O_locs = local_values_vmap(vstate.parameters, σ, σp, mels)
    O_locs_sum = jnp.sum(O_locs, axis=1)
    Ō = statistics(O_locs_sum)

    # The first part of the energy gradient: compute the vjp.
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(
        σp, σ
    )

    O_locs = O_locs.reshape(-1)  # added
    σ_σp = σ_σp.reshape((-1, σ_σp.shape[-1]))  # added

    _, vjp_fun = nkjax.vjp(
        lambda w: vstate._apply_fun({"params": w}, σ_σp),
        vstate.parameters,
        conjugate=True,
    )

    der_loc_vals = vjp_fun(O_locs / n_samples_diag)[0]

    der_loc_vals = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_loc_vals,
        vstate.parameters,
    )

    # The second part of the energy gradient
    _, vjp_fun_diag = nkjax.vjp(
        lambda w: vstate.diagonal._apply_fun({"params": w}, σ),
        vstate.parameters,
        conjugate=True  # true for complex
        # conjugate=False # for real; true for complex
    )

    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]
    der_logs_diag_ave = jax.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    # the first part of the purity gradient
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
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_logs_ave,
        vstate.parameters,
    )

    ## add two parts (energy, entropy) together
    grads = tree_map(
        lambda x, y, z: beta * (x - Ō.mean * y) + 2 * (z - y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    grads = jax.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        grads,
        vstate.parameters,
    )

    # return Ō, grads
    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grads)
