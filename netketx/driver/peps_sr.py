r"""Stochastic reconfiguration for open PEPS that stores only the sampled part of the Jacobian.

A configuration :math:`\sigma` selects one physical component of every site tensor. The other
components do not enter :math:`\psi(\sigma)`, so the row of the Jacobian is

.. math::

    O_{\sigma, (x, s, a)} = \delta_{s, \sigma_x} E^x_{\sigma, a}, \qquad
    (O O^\dagger)_{\sigma \sigma'} = \sum_x \delta_{\sigma_x, \sigma'_x} \,
        (E^x E^{x \dagger})_{\sigma \sigma'},

with the environments :math:`E^x` of ``netketx.peps``. Storing :math:`E` takes a factor ``d``
less memory than the Jacobian. ``_overlaps`` accumulates the kernel site by site in double precision;
:math:`E` itself and the products can be in single precision.
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from netket.driver import VMC_SR
from netket.stats import statistics
from netket.utils import struct

from netketx._batch import map_samples
from netketx.models.peps import PEPSOpenRotated
from netketx.operator import PatchOperator
from netketx.peps.boundary import rotate
from netketx.peps.gauge import balance, site_norms

from ._overlaps import site_overlaps
from ._srt import energies_and_jacobian


@partial(jax.jit, static_argnames=("model", "chunk_size", "dtype"))
def sampled_environments(
    model, parameters, samples, terms=None, *, chunk_size=None, dtype=None
):
    """The part (n_samples, L, L, D, D, D, D) of the Jacobian that the samples select.

    With the ``terms`` of a ``PatchOperator`` the same boundaries also give its local estimators.

    Returns:
        The local estimators, or None, and the environments.
    """
    network = model.apply({"params": parameters}, dtype, method=model.network)
    qn = model.labels(samples)

    def one(network, qn, terms):
        if terms is None:
            return None, network.log_derivative(qn)[1]
        return network.local_energy_and_derivative(qn, terms)

    return map_samples(one, (False, True, False), chunk_size)(network, qn, terms)


def energies_and_environments(state, operator, *, chunk_size=None, dtype=None):
    """``energies_and_jacobian`` for an open PEPS, whose Jacobian is given by the environments."""
    sample = partial(
        sampled_environments,
        state.model,
        state.parameters,
        chunk_size=chunk_size,
        dtype=dtype,
    )
    return energies_and_jacobian(state, operator, PatchOperator, dtype, sample)


def sample_weights(state, samples, *, chunk_size=None):
    r"""Weights of mean one that turn samples of :math:`|\psi|^p` into those of :math:`|\psi|^2`.

    Returns:
        None for ``p = 2``, the default ``machine_pow`` of a sampler.
    """
    power = 2 - float(state.sampler.machine_pow)
    if power == 0:
        return None
    log_sizes = sampled_log_amplitudes(
        state.model, state.parameters, samples, chunk_size=chunk_size
    ).real
    log_sizes = log_sizes.astype(jnp.result_type(log_sizes, jnp.float64))
    return len(samples) * jax.nn.softmax(power * log_sizes)


@partial(jax.jit, static_argnames=("model", "chunk_size"))
def sampled_log_amplitudes(model, parameters, samples, *, chunk_size=None):
    r"""Complex :math:`\ln\psi` of the samples, also for a model that returns :math:`\psi`."""
    network = model.apply({"params": parameters}, method=model.network)

    def one(network, qn):
        return network.log_amplitude(qn)

    qn = model.labels(samples)
    return map_samples(one, (False, True), chunk_size)(network, qn)


def weighted_statistics(values, weights):
    """``netket.stats.statistics`` of a weighted average.

    The mean and the variance are those of the weighted samples. The error is that of the ratio of
    averages to first order.
    """
    if weights is None:
        return statistics(values)
    weights = weights.reshape(values.shape)
    mean = jnp.mean(weights * values)
    variance = jnp.mean(weights * jnp.abs(values - mean) ** 2)
    return statistics(mean + weights * (values - mean)).replace(variance=variance)


@partial(jax.jit, static_argnames=("model", "solver_fn", "cancellation"))
def sampled_srt(
    model,
    local_energies,
    environments,
    parameters,
    samples,
    *,
    diag_shift,
    solver_fn,
    proj_reg=None,
    momentum=None,
    old_updates=None,
    clip=None,
    max_change=None,
    weights=None,
    cancellation=0,
):
    """The update of ``netket``'s minSR and SPRING from sampled environments.

    Args:
        model: an open PEPS with ``site_tensors`` and ``labels``.
        local_energies: one per sample.
        environments: from ``sampled_environments``, in any precision.
        parameters: the parameters of the model, all real or all complex.
        samples: (n_samples, L * L).
        clip, max_change, cancellation: see ``VMC_SR_PEPS``.
        weights: from ``sample_weights``.

    Returns:
        The update, the update to pass as ``old_updates`` next time, and the information of the solver.
    """

    def build(p):
        return model.apply({"params": p}, method=model.site_tensors)

    # The tensors are an affine function of the parameters: a fixed offset, a permutation and padding.
    tensors, to_parameters = jax.vjp(build, parameters)
    _, used = jax.jvp(build, (parameters,), (jax.tree.map(jnp.ones_like, parameters),))
    L, d = tensors.shape[1:3]
    n = len(samples)
    qn = model.labels(samples)
    double = jnp.result_type(tensors.dtype, jnp.float64)
    shared = isinstance(model, PEPSOpenRotated)
    used = used.real.astype(environments.real.dtype)
    arrays, prepare = (environments, qn), _one_site
    if shared:
        arrays, prepare = _fold(environments, qn), _one_orbit
        used = used[: L // 2, : L // 2]
    kernel = site_overlaps(
        prepare, arrays, used, double, L=L, padded=environments.ndim == 7
    )
    # (sample, site, bonds). A transposed copy, to scan over the sites, would double the memory.
    environments = environments.reshape(n, L * L, -1)
    states = qn.reshape(n, L * L)
    sites = jnp.arange(L * L)
    p = jnp.full(n, 1 / n) if weights is None else weights / jnp.sum(weights)
    root = jnp.sqrt(p)
    kernel = kernel - p @ kernel - (kernel @ p)[:, None] + p @ kernel @ p
    kernel = metric = root[:, None] * kernel * root
    kernel = kernel + diag_shift * jnp.eye(n)
    if proj_reg is not None:
        kernel = kernel + proj_reg * jnp.outer(root, root)

    local_energies = local_energies.reshape(-1)
    if clip is not None:
        local_energies = _clip(local_energies, clip, p)
    rhs = 2 * root * (local_energies - p @ local_energies)

    def pull(coefficients):
        """The parameters from the derivatives of the samples, conjugated, times ``coefficients``."""

        def at_site(x):
            E, state = environments[:, x], states[:, x]
            weighted = E.astype(double).conj() * coefficients[:, None]
            return jax.ops.segment_sum(weighted, state, d)

        out = jax.lax.map(at_site, sites).reshape(tensors.shape)
        # The transpose of a permutation with padding is its inverse on the used entries. It also adds
        # the derivatives of the sites that share a tensor.
        return to_parameters(out.astype(tensors.dtype))[0]

    def push(update):
        """The change of the samples' ``ln(psi)`` along an update, without its mean and weighted."""
        _, new = jax.jvp(build, (parameters,), (update,))
        new = new.reshape(L * L, d, -1)

        def overlap(total, site):
            x, new = site
            E, state = environments[:, x], states[:, x]
            return total + jnp.sum(E.astype(double) * new[state], axis=1), None

        change, _ = jax.lax.scan(overlap, jnp.zeros(n, double), (sites, new))
        return root * (change - p @ change)

    if momentum is not None:
        rhs = rhs - momentum * push(old_updates)
    penalty_change, scale = 0, 1
    if cancellation:
        # (S + shift) x = F + g has the solution x = g / shift + y, (S + shift) y = F - S g / shift.
        (grown,) = to_parameters(tensors / site_norms(tensors) ** 2)
        penalty = jax.tree.map(
            lambda a, b: (2 * cancellation / diag_shift * (a - b)).astype(a.dtype),
            grown,
            pull(p),
        )
        penalty_change = push(penalty)
        rhs = rhs - penalty_change
    rhs = rhs if jnp.iscomplexobj(kernel) else rhs.real

    solution = solver_fn(kernel, rhs)
    solution, info = solution if isinstance(solution, tuple) else (solution, None)
    if max_change is not None:
        # The change of ln(psi) along the update, without the momentum.
        change = metric @ solution + penalty_change
        scale = jnp.minimum(1, max_change / jnp.linalg.norm(change))
        solution = solution * scale
    solution = root * solution
    solution = solution - p * jnp.sum(solution)

    update = pull(solution)
    if cancellation:
        update = jax.tree.map(
            lambda a, b: a + (scale * b).astype(a.dtype), update, penalty
        )
    if momentum is not None:
        update = jax.tree.map(
            lambda new, old: new + momentum * old, update, old_updates
        )
    return update, None if momentum is None else update, info or {}


def _one_site(E, states, used):
    """Rows (n, bonds) of a site, which overlap in the same state."""
    n, d = len(states), len(used)
    return E.reshape(n, -1) * used.reshape(d, -1)[states], states


def _one_orbit(E, states, used):
    """Rows (n, d * bonds) of four sites that share a tensor. In different states they all add to it."""
    n, d = len(states), len(used)
    selected = jax.nn.one_hot(states, d, dtype=used.dtype)
    E = E.reshape(n, 4, -1)
    rows = jnp.einsum("nkb,nks->nsb", E, selected, precision="highest")
    return (rows * used.reshape(d, -1)).reshape(n, -1), None


def _fold(environments, qn):
    """Environments and states of the four sites that share a tensor, in the frame of the upper left one.

    Returns:
        (n, L / 2, L / 2, 4, *bonds) and (n, L / 2, L / 2, 4).
    """
    half = qn.shape[1] // 2
    # ``rotate`` expects an axis of physical states. It becomes the axis of the four sites.
    environments = environments[:, :, :, None]
    folded, states = [], []
    for _ in range(4):
        folded.append(environments[:, :half, :half])
        states.append(qn[:, :half, :half])
        environments = jax.vmap(rotate)(environments)
        qn = jnp.rot90(qn, axes=(1, 2))
    return jnp.concatenate(folded, 3), jnp.stack(states, 3)


@partial(jax.jit, static_argnames=("model", "sweeps"))
def _balanced(model, parameters, sweeps, like):
    """The parameters of the balanced tensors, whose sites have the mean norm of those of ``like``."""

    def build(p):
        return model.apply({"params": p}, method=model.site_tensors)

    # The tensors are the parameters in another order plus a fixed offset.
    tensors, to_parameters = jax.vjp(build, parameters)
    norm = jnp.exp(jnp.mean(jnp.log(site_norms(build(like)))))
    (change,) = to_parameters(balance(tensors, sweeps, norm) - tensors)
    return jax.tree.map(jnp.add, parameters, change)


def _clip(values, width, p):
    """Move values further than ``width`` mean absolute deviations from the median to that distance.

    The deviations are averaged with the probabilities ``p``; the median is that of the samples.
    """
    if jnp.iscomplexobj(values):
        return _clip(values.real, width, p) + 1j * _clip(values.imag, width, p)
    center = jnp.median(values)
    bound = width * (p @ jnp.abs(values - center))
    return jnp.clip(values, center - bound, center + bound)


class VMC_SR_PEPS(VMC_SR):
    r"""``netket.driver.VMC_SR`` for open PEPS, with the Jacobian stored for the sampled states only.

    It takes the arguments of ``VMC_SR``. ``momentum`` and ``proj_reg`` select SPRING. The update is that
    of ``VMC_SR``: solving in the space of samples or of parameters gives the same result, and here the
    former is always used.

    A sampler with another ``machine_pow`` than 2 gives weighted averages. With 1 it visits the
    configurations near the zeros of :math:`\psi` more often, where the derivatives are large. Only the
    driver weights its averages: ``state.expect`` and the observables of ``run(obs=...)`` do not.

    Args:
        clip: bound the local energies in the gradient to this many mean absolute deviations from their
            median. A truncated amplitude is now and then far too small, and one such sample can spoil a
            step. The reported energies are not clipped.
        max_change: bound the root mean square change of :math:`\ln\psi` per unit of the learning rate.
        jacobian_dtype: precision of the stored environments, by default that of the model. If a
            ``PatchOperator`` has the same, energies and derivatives share their boundaries.
        balance: number of sweeps of ``netketx.peps.balance`` after every step, which changes the tensors
            and keeps the state up to its scale. The mean norm of the sites stays that of the start.
            Otherwise every step would increase it, and with it the weight of ``diag_shift``. It needs a
            tensor for every site and no ``momentum``, neither here nor in the optimizer.
        cancellation: weight of a penalty on :math:`\sum_i \ln |A_i|^2 - \ln \sum_\sigma |\psi(\sigma)|^2`
            for the site tensors :math:`A_i`. This difference grows when the terms of the contraction cancel, and
            then the truncation and the rounding lose the result. The gradient of the penalty needs no
            further contraction. ``diag_shift`` must not be zero.
    """

    _jacobian_dtype: Any = struct.field(pytree_node=False, serialize=False)
    _clip: float | None = struct.field(pytree_node=False, serialize=False)
    _max_change: float | None = struct.field(pytree_node=False, serialize=False)
    _balance: int = struct.field(pytree_node=False, serialize=False)
    _cancellation: float = struct.field(pytree_node=False, serialize=False)

    def __init__(
        self,
        *args,
        clip=None,
        max_change=None,
        jacobian_dtype=None,
        balance=0,
        cancellation=0,
        **kwargs,
    ):
        super().__init__(*args, use_ntk=True, on_the_fly=True, **kwargs)
        self._jacobian_dtype = jacobian_dtype
        self._clip = clip
        self._max_change = max_change
        self._balance = balance
        self._cancellation = float(cancellation)
        if balance and isinstance(self.state.model, PEPSOpenRotated):
            raise ValueError("The sites share tensors, so they cannot be balanced.")
        if balance and self.momentum is not None:
            raise ValueError("The momentum belongs to the tensors before balancing.")
        if self.momentum is not None:
            self._old_updates = jax.tree.map(jnp.zeros_like, self.state.parameters)

    def _local_loss(self, samples, local_energies, weights):
        """The statistics to report, and the local values whose covariance with the derivatives is the force."""
        return weighted_statistics(local_energies, weights), local_energies

    def update_parameters(self, dp):
        before = self.state.parameters
        super().update_parameters(dp)
        if self._balance:
            self.state.parameters = _balanced(
                self.state.model, self.state.parameters, self._balance, before
            )

    def compute_loss_and_update(self):
        state = self.state
        samples, local_energies, environments = energies_and_environments(
            state,
            self._ham,
            chunk_size=self.chunk_size_bwd,
            dtype=self._jacobian_dtype,
        )
        weights = sample_weights(state, samples, chunk_size=self.chunk_size_bwd)
        self._loss_stats, local_energies = self._local_loss(
            samples, local_energies, weights
        )

        def now(value):
            return value(self.step_count) if callable(value) else value

        momentum = now(self.momentum)
        self._dp, self._old_updates, self.info = sampled_srt(
            state.model,
            local_energies,
            environments,
            state.parameters,
            samples,
            diag_shift=now(self.diag_shift),
            solver_fn=self._linear_solver,
            proj_reg=now(self.proj_reg),
            momentum=momentum,
            old_updates=self._old_updates,
            clip=self._clip,
            max_change=self._max_change,
            weights=weights,
            cancellation=self._cancellation,
        )
        return self._loss_stats, self._dp
