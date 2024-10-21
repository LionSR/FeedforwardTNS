from functools import partial
from collections.abc import Callable

import jax
from jax import numpy as jnp
from flax.core.scope import CollectionFilter, DenyList  # noqa: F401

from netketx import jax as nkjax

from netket.stats import Stats, statistics
from netket.utils import mpi
from netket.utils.types import PyTree
from netket.utils.dispatch import dispatch

from netket.operator import AbstractOperator

from netketx.vqs import get_local_kernel_arguments, get_local_kernel

from .state import MCStatePsi


# Dispatch function to calculate expectation and forces
@dispatch
def expect_and_forces(
    vstate: MCStatePsi,
    Ô: AbstractOperator,
    chunk_size: None,
    *,
    mutable: CollectionFilter = False,
) -> tuple[Stats, PyTree]:
    σ, args = get_local_kernel_arguments(vstate, Ô)

    local_estimator_fun = get_local_kernel(vstate, Ô)

    Ō, Ō_grad, new_model_state = forces_expect_hermitian(
        local_estimator_fun,
        vstate._apply_fun,
        mutable,
        vstate.parameters,
        vstate.model_state,
        σ,
        args,
    )

    if mutable is not False:
        vstate.model_state = new_model_state

    return Ō, Ō_grad


# Function to calculate forces and expectation for hermitian operators
@partial(jax.jit, static_argnums=(0, 1, 2))
def forces_expect_hermitian(
    local_value_kernel: Callable,
    model_apply_fun: Callable,
    mutable: CollectionFilter,
    parameters: PyTree,
    model_state: PyTree,
    σ: jnp.ndarray,
    local_value_args: PyTree,
) -> tuple[PyTree, PyTree, PyTree]:
    # Define psi(w, σ) = <σ|ψ(w)>
    psi = lambda w, σ: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable)

    # Reshape σ if needed
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)
    # Get number of samples
    n_samples = σ.shape[0] * mpi.n_nodes

    O_loc = local_value_kernel(
        psi,
        parameters,
        σ,
        local_value_args,
    )

    Ō = statistics(O_loc.reshape((n_chains, -1)))

    O_loc -= Ō.mean

    # Compute the vjp, considering mutable state if present
    is_mutable = mutable is not False
    _, vjp_fun, *new_model_state = nkjax.vjp(
        lambda w: model_apply_fun({"params": w, **model_state}, σ, mutable=mutable),
        parameters,
        conjugate=True,
        has_aux=is_mutable,
    )

    Ō_grad = vjp_fun(jnp.conjugate(O_loc) / n_samples)[0]

    Ō_grad, _ = mpi.mpi_sum_jax(Ō_grad)

    new_model_state = new_model_state[0] if is_mutable else None

    return Ō, Ō_grad, new_model_state
