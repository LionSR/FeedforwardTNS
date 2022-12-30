from typing import Callable, Tuple
from functools import partial

import jax
import jax.numpy as jnp
from flax.core.scope import CollectionFilter
from jax import tree_map

import numpy as np

from netket.vqs import MCMixedState
from netket.operator import DiscreteOperator
from netket.utils import mpi
from netket import jax as nkjax
from netket.stats import Stats, statistics, mean
from netket.utils.types import PyTree, Array

from netket.vqs.mc import (
    get_local_kernel_arguments,
    get_local_kernel,
)

from .kernels import local_values_op_op_cost

# Mixed state, Hermitian operator
def expect_and_grad_operator(vstate: MCMixedState, Ô: DiscreteOperator):
    """
    Computes the expectation value of the operator Ô and its gradient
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

    # The first part of the gradient: compute the vjp.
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

    # der_loc_vals = vjp_fun(jnp.conjugate(O_locs) / n_samples_diag)[0]
    der_loc_vals = vjp_fun(O_locs / n_samples_diag)[0]
    der_loc_vals = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_loc_vals,
        vstate.parameters,
    )

    # The second part of the energy gradient:
    _, vjp_fun_diag = nkjax.vjp(
        lambda w: vstate.diagonal._apply_fun({"params": w}, σ),
        vstate.parameters,
        conjugate=True
        # conjugate=False
    )
    # der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_) / n_samples_diag)[0]
    der_logs_diag_ave = vjp_fun_diag(jnp.ones_like(_).real / n_samples_diag)[0]
    der_logs_diag_ave = jax.tree_map(
        lambda x, target: x / 2 if jnp.iscomplexobj(target) else x,
        der_logs_diag_ave,
        vstate.parameters,
    )

    # add two terms together
    # Ō_grad = tree_map(lambda x, y: x - Ō.mean*y, der_loc_vals, der_logs_diag_ave)
    Ō_grad = tree_map(lambda x, y: x - Ō.mean.real * y, der_loc_vals, der_logs_diag_ave)

    Ō_grad = jax.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else x.real).astype(
            target.dtype
        ),
        Ō_grad,
        vstate.parameters,
    )

    return Ō, jax.tree_map(lambda x: mpi.mpi_sum_jax(x)[0], Ō_grad)

# from .expect_forces import expect_and_forces
# from netketx.vqs.mc_mixed_state_jit import expect_and_forces
# from netketx.vqs import expect_and_forces

from .expect_forces import expect_and_forces

from netket.operator import AbstractOperator
from netket.utils.dispatch import Bool
from netket.utils.dispatch import TrueT, FalseT
from netket.vqs import expect_and_grad


@expect_and_grad.dispatch
def expect_and_grad_covariance(
    vstate: MCMixedState,
    operator: DiscreteOperator,
    use_covariance: TrueT,
    *,
    mutable: CollectionFilter,
) -> Tuple[Stats, PyTree]:

    Ō, Ō_grad = expect_and_forces(vstate, operator, mutable=mutable)
    Ō_grad = _force_to_grad(Ō_grad, vstate.parameters)
    return Ō, Ō_grad


@jax.jit
def _force_to_grad(Ō_grad, parameters):
    """
    Converts the forces vector F_k = cov(O_k, E_loc) to the observable gradient.
    In case of a complex target (which we assume to correspond to a holomorphic
    parametrization), this is the identity. For real-valued parameters, the gradient
    is 2 Re[F].
    """
    Ō_grad = jax.tree_map(
        lambda x, target: (x if jnp.iscomplexobj(target) else 2 * x.real).astype(
            target.dtype
        ),
        Ō_grad,
        parameters,
    )
    return Ō_grad