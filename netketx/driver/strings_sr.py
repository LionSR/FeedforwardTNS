r"""Stochastic reconfiguration for string-bond states and MPS without their Jacobian.

A configuration :math:`\sigma` selects one matrix of every site tensor. For an open chain the derivative
with respect to that matrix is the product of two vectors, the partial products to the left and to the
right, so

.. math::

    O_{\sigma, (x, s, a, b)} = \delta_{s, \sigma_x} \, l^x_{\sigma, a} r^x_{\sigma, b}, \qquad
    (O O^\dagger)_{\sigma \sigma'} = \sum_x \delta_{\sigma_x, \sigma'_x} \,
        (l^x_\sigma \cdot \bar l^x_{\sigma'}) (r^x_\sigma \cdot \bar r^x_{\sigma'}).

The :math:`D^2` derivatives of a site are never formed: the vectors take :math:`2D` numbers, and the
kernel :math:`2D` multiplications in place of :math:`d D^2`. The update is one matrix product per site. For a
closed chain the derivative has rank :math:`D` and is formed for the selected matrix.
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from netket._src.driver.vmc_sr import _MCMC_DIAGNOSTICS_MAX_LAG
from netket.driver import VMC_SR
from netket.stats import online_statistics, statistics
from netket.utils import struct

from netketx._batch import in_chunks
from netketx.chains import local_energy_and_factors
from netketx.models.utils import local_indices
from netketx.operator.pairs import PairOperator

from ._srt import energies_and_jacobian


@partial(jax.jit, static_argnames=("model", "chunk_size", "dtype", "impl"))
def sampled_factors(
    model, parameters, samples, terms=None, *, chunk_size=None, dtype=None, impl="auto"
):
    """The factors of the derivatives, and with the ``terms`` of a ``PairOperator`` its local estimators.

    Returns:
        The local estimators, or None, and the arrays ``left`` and ``right`` (sites, samples, rows, D)
        for all positions of all chains, one row for an open chain.
    """
    network = model.apply({"params": parameters}, dtype, impl, method=model.network)
    states, _ = local_indices(model.hilbert, samples)

    def evaluate(network, states, terms):
        energies, factors = local_energy_and_factors(network, states, terms)
        # The samples first, to join the chunks.
        return energies, jax.tree.map(lambda a: jnp.moveaxis(a, 2, 0), factors)

    energies, factors = in_chunks(evaluate, (False, True, False), chunk_size)(
        network, states, terms
    )
    n = len(states)
    return energies, jax.tree.map(
        lambda a: a.reshape(n, -1, *a.shape[-2:]).swapaxes(0, 1), factors
    )


@partial(jax.jit, static_argnames=("model", "solver_fn", "impl"))
def sampled_srt(
    model,
    local_energies,
    factors,
    parameters,
    samples,
    *,
    diag_shift,
    solver_fn,
    proj_reg=None,
    momentum=None,
    old_updates=None,
    impl="auto",
):
    """The update of ``netket``'s minSR and SPRING from the factors of the derivatives.

    Args:
        model: a model with a ``network()`` of chains.
        local_energies: one per sample.
        factors: from ``sampled_factors``, in any precision.
        parameters: the parameters of the model, all real or all complex.
        samples: (n_samples, sites).

    Returns:
        The update, the update to pass as ``old_updates`` next time, and the information of the solver.
    """

    def build(p):
        network = model.apply({"params": p}, None, impl, method=model.network)
        # Sites in the order of the factors: positions first, then chains.
        return network.tensors.swapaxes(0, 1), network

    # The tensors are an affine function of the parameters: a fixed offset, a permutation and padding.
    tensors, to_parameters, network = jax.vjp(build, parameters, has_aux=True)
    d = tensors.shape[2]
    n = len(samples)
    states = network.labels(local_indices(model.hilbert, samples)[0]).reshape(-1, n)
    # Positions behind the end of a short chain have no parameters.
    used = (np.array(network.paths).T >= 0).reshape(-1, 1, 1, 1)
    left, right = factors
    left = left * used
    double = jnp.result_type(tensors.dtype, jnp.float64)

    if network.closed:
        matrices = jnp.einsum("xnra,xnrb->xnab", left, right)
        left = matrices.reshape(*matrices.shape[:2], -1)
        right = jnp.ones_like(left, shape=(*left.shape[:2], 1))
    else:
        left, right = left[:, :, 0], right[:, :, 0]
    kernel = network.kernel.overlaps(left, right, states)
    kernel = kernel - kernel.mean(0) - kernel.mean(1)[:, None] + kernel.mean()
    kernel = kernel / n + diag_shift * jnp.eye(n)
    if proj_reg is not None:
        kernel = kernel + proj_reg / n

    local_energies = local_energies.reshape(-1)
    rhs = 2 * (local_energies - jnp.mean(local_energies)) / jnp.sqrt(n)
    if momentum is not None:
        _, old, _ = jax.jvp(build, (parameters,), (old_updates,), has_aux=True)
        old = old.reshape(len(states), d, left.shape[-1], right.shape[-1])

        def move(site):
            l, r, state, old = site
            moved = jnp.einsum("na,sab,nb->ns", l.astype(double), old, r)
            return jnp.take_along_axis(moved, state[:, None], axis=1)[:, 0]

        change = jnp.sum(jax.lax.map(move, (left, right, states, old)), axis=0)
        rhs = rhs - momentum * (change - change.mean()) / jnp.sqrt(n)
    rhs = rhs if jnp.iscomplexobj(kernel) else rhs.real

    solution = solver_fn(kernel, rhs)
    solution, info = solution if isinstance(solution, tuple) else (solution, None)
    solution = (solution - solution.mean()) / jnp.sqrt(n)

    def pull(site):
        l, r, state = (a.conj() for a in site)
        weights = jax.nn.one_hot(state, d, dtype=double) * solution[:, None]
        weighted = weights[..., None] * r[:, None]
        return jnp.einsum("na,nsb->sab", l.astype(double), weighted)

    update = jax.lax.map(pull, (left, right, states))
    # The transpose of a permutation with padding is its inverse on the used entries.
    (update,) = to_parameters(update.reshape(tensors.shape).astype(tensors.dtype))
    if momentum is not None:
        update = jax.tree.map(
            lambda new, old: new + momentum * old, update, old_updates
        )
    return update, None if momentum is None else update, info or {}


def _check_separate_tensors(model, parameters):
    """The tensors must be the parameters, up to an offset, with every parameter at one place."""

    def build(p):
        return model.apply({"params": p}, method=model.network).tensors

    tensors, pullback = jax.vjp(build, parameters)
    (uses,) = pullback(jnp.ones_like(tensors))
    if any(bool(jnp.any(u != 1)) for u in jax.tree.leaves(uses)):
        raise NotImplementedError(
            "The sites of a chain share a tensor, or the model is a density matrix. "
            "Use the drivers of netket."
        )


class VMC_SR_Strings(VMC_SR):
    r"""``netket.driver.VMC_SR`` for products of chains, with the Jacobian in factorized form.

    It takes the arguments of ``VMC_SR``. ``momentum`` and ``proj_reg`` select SPRING. The update is that
    of ``VMC_SR``: solving in the space of samples or of parameters gives the same result, and here the
    former is always used. ``mode`` has no effect. The state must be sampled, not a ``FullSumState``.

    Args:
        jacobian_dtype: precision of the factors, by default that of the model. If a ``PairOperator`` has
            the same, energies and derivatives share their partial products.
        impl: implementation of the contractions, see ``netketx.chains.kernels``.
    """

    _jacobian_dtype: Any = struct.field(pytree_node=False, serialize=False)
    _impl: str = struct.field(pytree_node=False, serialize=False)

    def __init__(self, *args, jacobian_dtype=None, impl="auto", **kwargs):
        super().__init__(*args, use_ntk=True, on_the_fly=True, **kwargs)
        _check_separate_tensors(self.state.model, self.state.parameters)
        self._jacobian_dtype = jacobian_dtype
        self._impl = impl
        if self.momentum is not None:
            self._old_updates = jax.tree.map(jnp.zeros_like, self.state.parameters)

    def compute_loss_and_update(self):
        state, operator = self.state, self._ham

        def sample(samples, terms):
            return sampled_factors(
                state.model,
                state.parameters,
                samples,
                terms,
                chunk_size=self.chunk_size_bwd,
                dtype=self._jacobian_dtype,
                impl=self._impl,
            )

        samples, local_energies, factors = energies_and_jacobian(
            state, operator, PairOperator, self._jacobian_dtype, sample
        )
        self._loss_stats = statistics(local_energies)
        # The moving average over the steps that ``VMC_SR`` logs next to the energy.
        decay = self._mcmc_convergence_diagnostics_ema_decay
        if decay is not None:
            old = self._loss_stats_online
            self._loss_stats_online = online_statistics(
                local_energies,
                old_estimator=None if old is None or old.n_samples == 0 else old,
                decay=decay,
                max_lag=_MCMC_DIAGNOSTICS_MAX_LAG,
            )

        def now(value):
            return value(self.step_count) if callable(value) else value

        self._dp, self._old_updates, self.info = sampled_srt(
            state.model,
            local_energies,
            factors,
            state.parameters,
            samples,
            diag_shift=now(self.diag_shift),
            solver_fn=self._linear_solver,
            proj_reg=now(self.proj_reg),
            momentum=now(self.momentum),
            old_updates=self._old_updates,
            impl=self._impl,
        )
        return self._loss_stats, self._dp
