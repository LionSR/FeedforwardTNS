r"""Stochastic reconfiguration for open PEPS that stores only the sampled part of the Jacobian.

A configuration :math:`\sigma` selects one physical component of every site tensor. The other
components do not enter :math:`\psi(\sigma)`, so the row of the Jacobian is

.. math::

    O_{\sigma, (x, s, a)} = \delta_{s, \sigma_x} E^x_{\sigma, a}, \qquad
    (O O^\dagger)_{\sigma \sigma'} = \sum_x \delta_{\sigma_x, \sigma'_x} \,
        (E^x E^{x \dagger})_{\sigma \sigma'},

with the environments :math:`E^x` of ``netketx.peps``. Storing :math:`E` takes a factor ``d``
less memory than the Jacobian. The kernel is accumulated site by site in double precision;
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
from netketx.models.utils import local_indices
from netketx.operator import PatchOperator
from netketx.peps import local_energy_and_derivative
from netketx.peps.boundary import rotate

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
    L = network.tensors.shape[0]
    qn = local_indices(model.hilbert, samples)[0].reshape(-1, L, L)

    def one(network, qn, terms):
        if terms is None:
            return None, network.log_derivative(qn)[1]
        return local_energy_and_derivative(network, qn, terms)

    return map_samples(one, (False, True, False), chunk_size)(network, qn, terms)


@partial(jax.jit, static_argnames=("model", "solver_fn"))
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
):
    """The update of ``netket``'s minSR and SPRING from sampled environments.

    Args:
        model: an open PEPS with ``site_tensors``.
        local_energies: one per sample.
        environments: from ``sampled_environments``, in any precision.
        parameters: the parameters of the model, all real or all complex.
        samples: (n_samples, L * L).
        clip, max_change: see ``VMC_SR_PEPS``.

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
    qn = local_indices(model.hilbert, samples)[0].reshape(n, L, L)
    # One site at a time: (site, sample, bonds).
    shared = isinstance(model, PEPSOpenRotated)
    folded = _fold(environments, qn) if shared else None
    environments = environments.reshape(n, L * L, -1).swapaxes(0, 1)
    states = qn.reshape(n, L * L).T
    used = used[:, :, 0].real.astype(environments.real.dtype)
    double = jnp.result_type(tensors.dtype, jnp.float64)

    # The products are at least in single precision, and the sum over the sites is in double.
    wide = jnp.result_type(environments.dtype, jnp.float32)
    gram = partial(jnp.matmul, precision="highest", preferred_element_type=wide)

    def add_site(kernel, site):
        E, state, used = site
        E = E * used
        product = gram(E, E.conj().T)
        return kernel + product * (state[:, None] == state), None

    def add_orbit(kernel, orbit):
        # Four sites, in different states, contribute to the derivative of one tensor.
        E, state, used = orbit
        selected = jax.nn.one_hot(state, d, dtype=used.dtype)
        E = jnp.einsum("nkb,nks->nsb", E * used, selected).reshape(n, -1)
        return kernel + gram(E, E.conj().T), None

    if shared:
        half = L // 2
        used = used[:half, :half].reshape(half * half, -1)
        add, per_tensor = add_orbit, (*folded, used)
    else:
        add, per_tensor = add_site, (environments, states, used.reshape(L * L, -1))
    kernel, _ = jax.lax.scan(add, jnp.zeros((n, n), double), per_tensor)
    kernel = kernel - kernel.mean(0) - kernel.mean(1)[:, None] + kernel.mean()
    kernel = metric = kernel / n
    kernel = kernel + diag_shift * jnp.eye(n)
    if proj_reg is not None:
        kernel = kernel + proj_reg / n

    local_energies = local_energies.reshape(-1)
    if clip is not None:
        local_energies = _clip(local_energies, clip)
    centered = local_energies - jnp.mean(local_energies)
    rhs = 2 * centered / jnp.sqrt(n)
    if momentum is not None:
        _, old = jax.jvp(build, (parameters,), (old_updates,))
        old = old.reshape(L * L, d, -1)

        def overlap(total, site):
            E, state, old = site
            return total + jnp.sum(E.astype(double) * old[state], axis=1), None

        change, _ = jax.lax.scan(
            overlap, jnp.zeros(n, double), (environments, states, old)
        )
        rhs = rhs - momentum * (change - change.mean()) / jnp.sqrt(n)
    rhs = rhs if jnp.iscomplexobj(kernel) else rhs.real

    solution = solver_fn(kernel, rhs)
    solution, info = solution if isinstance(solution, tuple) else (solution, None)
    if max_change is not None:
        # The change of ln(psi) along the update, without the momentum.
        change = jnp.linalg.norm(metric @ solution)
        solution = solution * jnp.minimum(1, max_change / change)
    solution = (solution - solution.mean()) / jnp.sqrt(n)

    def pull(site):
        E, state = site
        weighted = E.astype(double).conj() * solution[:, None]
        return jax.ops.segment_sum(weighted, state, d)

    update = jax.lax.map(pull, (environments, states)).reshape(tensors.shape)
    # The transpose of a permutation with padding is its inverse on the used entries. It also adds
    # the derivatives of the sites that share a tensor.
    (update,) = to_parameters(update.astype(tensors.dtype))
    if momentum is not None:
        update = jax.tree.map(
            lambda new, old: new + momentum * old, update, old_updates
        )
    return update, None if momentum is None else update, info or {}


def _fold(environments, qn):
    """Environments and states of the four sites that share a tensor, in the frame of the upper left one.

    Returns:
        ((L / 2)^2, n, 4, bonds) and ((L / 2)^2, n, 4).
    """
    half = qn.shape[1] // 2
    environments = environments[:, :, :, None]
    folded, states = [], []
    for _ in range(4):
        folded.append(environments[:, :half, :half])
        states.append(qn[:, :half, :half])
        environments = jax.vmap(rotate)(environments)
        qn = jnp.rot90(qn, axes=(1, 2))
    n, orbits = len(qn), half * half
    folded = jnp.stack(folded, 3).reshape(n, orbits, 4, -1)
    states = jnp.stack(states, 3).reshape(n, orbits, 4)
    return folded.swapaxes(0, 1), states.swapaxes(0, 1)


def _clip(values, width):
    """Move values further than ``width`` mean absolute deviations from the median to that distance."""
    if jnp.iscomplexobj(values):
        return _clip(values.real, width) + 1j * _clip(values.imag, width)
    center = jnp.median(values)
    bound = width * jnp.mean(jnp.abs(values - center))
    return jnp.clip(values, center - bound, center + bound)


class VMC_SR_PEPS(VMC_SR):
    r"""``netket.driver.VMC_SR`` for open PEPS, with the Jacobian stored for the sampled states only.

    It takes the arguments of ``VMC_SR``. ``momentum`` and ``proj_reg`` select SPRING. The update is that
    of ``VMC_SR``: solving in the space of samples or of parameters gives the same result, and here the
    former is always used.

    Args:
        clip: bound the local energies in the gradient to this many mean absolute deviations from their
            median. A truncated amplitude is now and then far too small, and one such sample can spoil a
            step. The reported energies are not clipped.
        max_change: bound the root mean square change of :math:`\ln\psi` per unit of the learning rate.
        jacobian_dtype: precision of the stored environments, by default that of the model. If a
            ``PatchOperator`` has the same, energies and derivatives share their boundaries.
    """

    _jacobian_dtype: Any = struct.field(pytree_node=False, serialize=False)
    _clip: float | None = struct.field(pytree_node=False, serialize=False)
    _max_change: float | None = struct.field(pytree_node=False, serialize=False)

    def __init__(
        self, *args, clip=None, max_change=None, jacobian_dtype=None, **kwargs
    ):
        super().__init__(*args, use_ntk=True, on_the_fly=True, **kwargs)
        self._jacobian_dtype = jacobian_dtype
        self._clip = clip
        self._max_change = max_change
        if self.momentum is not None:
            self._old_updates = jax.tree.map(jnp.zeros_like, self.state.parameters)

    def compute_loss_and_update(self):
        state, operator = self.state, self._ham

        def sample(samples, terms):
            return sampled_environments(
                state.model,
                state.parameters,
                samples,
                terms,
                chunk_size=self.chunk_size_bwd,
                dtype=self._jacobian_dtype,
            )

        samples, local_energies, environments = energies_and_jacobian(
            state, operator, PatchOperator, self._jacobian_dtype, sample
        )
        self._loss_stats = statistics(local_energies)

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
        )
        return self._loss_stats, self._dp
