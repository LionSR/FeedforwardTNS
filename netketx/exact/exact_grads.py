import jax
import jax.numpy as jnp
from jax import tree_map
from functools import partial

import numpy as np

from netket.vqs import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax


def local_values_op_op_cost_exact(logpsi, pars, σ, σp, mel):
    """
    local_value kernel for MCMixedState and generic operators
    """
    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(0, None))(σp, σ)
    return mel * jnp.exp(logpsi(pars, σ_σp))


def expect_and_grad(vstate: MCMixedState, Ô: DiscreteOperator):
    """
    Monte Carlo approximations to the expectation value and gradient of the operator Ô of the variational state vstate
    """

    logpsi = lambda w, σ: vstate._apply_fun({"params": w}, σ)
    # logpsi_diag = lambda w, σ: vstate.diagonal._apply_fun({"params": w}, σ)

    local_values_vmap_exact = jax.vmap(
        partial(local_values_op_op_cost_exact, logpsi),
        in_axes=(None, 0, 0, 0),
        out_axes=0,
    )

    σ = vstate.diagonal.hilbert.all_states()
    σp, mels = Ô.get_conn_padded(np.asarray(σ.reshape((-1, σ.shape[-1]))))

    O_locs = local_values_vmap_exact(vstate.parameters, σ, σp, mels)

    O_locs_sum = jnp.sum(O_locs)
    ρss_sum = jnp.sum(jnp.exp(vstate.diagonal.log_value(σ)))
    Ō = O_locs_sum / ρss_sum

    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)

    _, vjp_fun = nkjax.vjp(
        lambda w: vstate._apply_fun({"params": w}, σ_σp),
        vstate.parameters,
        conjugate=True,
    )

    der_loc_vals = vjp_fun(O_locs / ρss_sum)[0]

    der_loc_vals = jax.tree_util.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_loc_vals,
        vstate.parameters,
    )

    _, vjp_fun_diag = nkjax.vjp(
        lambda w: jnp.exp(vstate.diagonal._apply_fun({"params": w}, σ)),
        vstate.parameters,
        conjugate=True,
    )
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / ρss_sum)[0]

    der_logs_diag_ave = jax.tree_util.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    # add two terms together
    Ō_grad = tree_map(lambda x, y: x - Ō * y, der_loc_vals, der_logs_diag_ave)

    Ō_grad = jax.tree_util.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        Ō_grad,
        vstate.parameters,
    )

    return Ō, jax.tree_util.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad)


def entropy_grad(vstate: MCMixedState):
    """
    Monte Carlo approximation to the gradient of the entropy of the variational state vstate
    """
    σ = vstate.diagonal.hilbert.all_states()
    σσp = vstate.hilbert.all_states()
    rho_σσp = jnp.exp(vstate.log_value(σσp))
    rho_σpσ = jnp.conj(rho_σσp)
    ρ_σσp_squared = jnp.exp(vstate.log_value(σσp) + jnp.conj(vstate.log_value(σσp)))
    ρ_σσp_squared_sum = jnp.sum(ρ_σσp_squared)
    ρss_sum = jnp.sum(jnp.exp(vstate.diagonal.log_value(σ)))

    _, vjp_fun = nkjax.vjp(
        lambda w: jnp.exp(vstate._apply_fun({"params": w}, σσp)),
        vstate.parameters,
        conjugate=False,
    )

    der_logs_ave = vjp_fun(rho_σpσ / ρ_σσp_squared_sum)[0]

    der_logs_ave = jax.tree_util.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_logs_ave,
        vstate.parameters,
    )

    _, vjp_fun_diag = nkjax.vjp(
        lambda w: jnp.exp(vstate.diagonal._apply_fun({"params": w}, σ)),
        vstate.parameters,
        conjugate=False,
    )
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / ρss_sum)[0]

    der_logs_diag_ave = jax.tree_util.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    # add two terms together
    grad = tree_map(lambda y, z: 2 * (y - z), der_logs_ave, der_logs_diag_ave)
    # note that the sign is chosen such that it can be used for entropy maximaization

    grad = jax.tree_util.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grad,
        vstate.parameters,
    )

    return jax.tree_util.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grad)


# Mixed state, Hermitian operator, Renyi free energy
def free_energy_and_grad(vstate: MCMixedState, Ô: DiscreteOperator, beta):
    """
    Monte Carlo approximation to the free energy and the gradients of the free energy of the variational state vstate
    """
    logpsi = lambda w, σ: vstate._apply_fun({"params": w}, σ)
    # logpsi_diag = lambda w, σ: vstate.diagonal._apply_fun({"params": w}, σ)

    local_values_vmap_exact = jax.vmap(
        partial(local_values_op_op_cost_exact, logpsi),
        in_axes=(None, 0, 0, 0),
        out_axes=0,
    )

    σ = vstate.diagonal.hilbert.all_states()
    σp, mels = Ô.get_conn_padded(np.asarray(σ.reshape((-1, σ.shape[-1]))))

    O_locs = local_values_vmap_exact(vstate.parameters, σ, σp, mels)

    O_locs_sum = jnp.sum(O_locs)
    ρss_sum = jnp.sum(jnp.exp(vstate.diagonal.log_value(σ)))
    Ō = O_locs_sum / ρss_sum

    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)

    _, vjp_fun = nkjax.vjp(
        lambda w: vstate._apply_fun({"params": w}, σ_σp),
        vstate.parameters,
        conjugate=False,
    )

    der_loc_vals = vjp_fun(O_locs / ρss_sum)[0]

    der_loc_vals = jax.tree_util.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_loc_vals,
        vstate.parameters,
    )

    _, vjp_fun_diag = nkjax.vjp(
        lambda w: jnp.exp(vstate.diagonal._apply_fun({"params": w}, σ)),
        vstate.parameters,
        conjugate=False,
    )
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / ρss_sum)[0]

    der_logs_diag_ave = jax.tree_util.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    σ = vstate.diagonal.hilbert.all_states()
    σσp = vstate.hilbert.all_states()
    rho_σσp = jnp.exp(vstate.log_value(σσp))
    rho_σpσ = jnp.conj(rho_σσp)
    ρ_σσp_squared = jnp.exp(vstate.log_value(σσp) + jnp.conj(vstate.log_value(σσp)))
    ρ_σσp_squared_sum = jnp.sum(ρ_σσp_squared)

    _, vjp_fun = nkjax.vjp(
        lambda w: jnp.exp(vstate._apply_fun({"params": w}, σσp)),
        vstate.parameters,
        conjugate=False,
    )

    der_logs_ave = vjp_fun(rho_σpσ / ρ_σσp_squared_sum)[0]

    der_logs_ave = jax.tree_util.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_logs_ave,
        vstate.parameters,
    )

    # add two parts (energy, entropy) together
    grad = tree_map(
        lambda x, y, z: beta * (x - Ō * y) + 2 * (z - y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    grad = jax.tree_util.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grad,
        vstate.parameters,
    )

    return Ō, jax.tree_util.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grad)


# Mixed state, Hermitian operator, Renyi finite energy
def finite_energy_and_grad(vstate: MCMixedState, Ô: DiscreteOperator, lamda, E):
    """
    Monte Carlo approximation to the finite energy and the gradients of the finite energy of the variational state vstate
    """
    logpsi = lambda w, σ: vstate._apply_fun({"params": w}, σ)
    # logpsi_diag = lambda w, σ: vstate.diagonal._apply_fun({"params": w}, σ)

    local_values_vmap_exact = jax.vmap(
        partial(local_values_op_op_cost_exact, logpsi),
        in_axes=(None, 0, 0, 0),
        out_axes=0,
    )

    σ = vstate.diagonal.hilbert.all_states()
    σp, mels = Ô.get_conn_padded(np.asarray(σ.reshape((-1, σ.shape[-1]))))

    O_locs = local_values_vmap_exact(vstate.parameters, σ, σp, mels)

    O_locs_sum = jnp.sum(O_locs)
    ρss_sum = jnp.sum(jnp.exp(vstate.diagonal.log_value(σ)))
    Ō = O_locs_sum / ρss_sum

    σ_σp = jax.vmap(lambda σp, σ: jnp.hstack((σp, σ)), in_axes=(1, None), out_axes=1)(σp, σ)

    _, vjp_fun = nkjax.vjp(
        lambda w: vstate._apply_fun({"params": w}, σ_σp),
        vstate.parameters,
        conjugate=False,
    )

    der_loc_vals = vjp_fun(O_locs / ρss_sum)[0]

    der_loc_vals = jax.tree_util.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_loc_vals,
        vstate.parameters,
    )

    _, vjp_fun_diag = nkjax.vjp(
        lambda w: jnp.exp(vstate.diagonal._apply_fun({"params": w}, σ)),
        vstate.parameters,
        conjugate=False,
    )
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / ρss_sum)[0]

    der_logs_diag_ave = jax.tree_util.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    σ = vstate.diagonal.hilbert.all_states()
    σσp = vstate.hilbert.all_states()
    rho_σσp = jnp.exp(vstate.log_value(σσp))
    rho_σpσ = jnp.conj(rho_σσp)
    ρ_σσp_squared = jnp.exp(vstate.log_value(σσp) + jnp.conj(vstate.log_value(σσp)))
    ρ_σσp_squared_sum = jnp.sum(ρ_σσp_squared)

    _, vjp_fun = nkjax.vjp(
        lambda w: jnp.exp(vstate._apply_fun({"params": w}, σσp)),
        vstate.parameters,
        conjugate=False,
    )

    der_logs_ave = vjp_fun(rho_σpσ / ρ_σσp_squared_sum)[0]

    der_logs_ave = jax.tree_util.tree_map(
        lambda x, target: jnp.conj(x) / 2 if jnp.iscomplexobj(target) else x,
        der_logs_ave,
        vstate.parameters,
    )

    # add two parts (energy, entropy) together
    grad = tree_map(
        lambda x, y, z: 2 * (z - y) + lamda**2 * (Ō - E) * (x - Ō * y),
        der_loc_vals,
        der_logs_diag_ave,
        der_logs_ave,
    )

    grad = jax.tree_util.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(target.dtype),
        grad,
        vstate.parameters,
    )

    return Ō, jax.tree_util.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], grad)
