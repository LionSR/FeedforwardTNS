r"""Stochastic reconfiguration for open PEPS that stores only the sampled part of the Jacobian.

A configuration :math:`\sigma` selects one physical component of every site tensor. The other
components do not enter :math:`\psi(\sigma)`, so the row of the Jacobian is

.. math::

    O_{\sigma, (x, s, a)} = \delta_{s, \sigma_x} E^x_{\sigma, a}, \qquad
    (O O^\dagger)_{\sigma \sigma'} = \sum_x \delta_{\sigma_x, \sigma'_x} \,
        (E^x E^{x \dagger})_{\sigma \sigma'},

with the environments :math:`E^x` of ``netketx.peps``. Storing :math:`E` takes a factor ``d``
less memory than the Jacobian, and the bonds that a site at the edge lacks take none. ``_overlaps``
accumulates the kernel site by site in double precision; :math:`E` itself and the products can be in
single precision.
"""

import math
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import optax
from netket._src.driver.vmc_sr import _MCMC_DIAGNOSTICS_MAX_LAG
from netket.driver import VMC_SR
from netket.stats import online_statistics, statistics
from netket.utils import struct

from netketx._batch import map_samples
from netketx.models.peps import PEPSOpenRotated
from netketx.operator import PatchOperator
from netketx.peps.boundary import rotate
from netketx.peps.gauge import balance, site_norms
from netketx.peps.kernels.einsum import wide

from ._overlaps import lower_product, site_overlaps, split_sites
from ._srt import energies_and_jacobian


@partial(jax.jit, static_argnames=("model", "chunk_size", "dtype"))
def sampled_environments(
    model, parameters, samples, terms=None, *, chunk_size=None, dtype=None
):
    """The part of the Jacobian that the samples select, a tuple of arrays from ``split_sites``.

    An array has the axes of the samples, of the sites that lack the same bonds, and of the bonds. If four
    sites share a tensor, it has an axis for them in front of the bonds.

    With the ``terms`` of a ``PatchOperator`` the same boundaries also give its local estimators.

    Returns:
        The local estimators, or None, and the environments.
    """
    network = model.apply({"params": parameters}, dtype, method=model.network)
    qn = model.labels(samples)

    def one(network, qn, terms):
        if terms is None:
            energy, derivative = None, network.log_derivative(qn)[1]
        else:
            energy, derivative = network.local_energy_and_derivative(qn, terms)
        if isinstance(model, PEPSOpenRotated):
            derivative = _fold(derivative[:, :, None])
        return energy, split_sites(derivative, len(qn))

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


def _reweighted(values, weights):
    """Values whose plain average is the weighted one."""
    if weights is None:
        return values
    weights = weights.reshape(values.shape)
    mean = jnp.mean(weights * values)
    return mean + weights * (values - mean)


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
    return statistics(_reweighted(values, weights)).replace(variance=variance)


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

    n = len(samples)
    p = jnp.full(n, 1 / n) if weights is None else weights / jnp.sum(weights)
    root = jnp.sqrt(p)
    push, pull, _, states, used, double = _derivative_maps(
        model, parameters, environments, samples, p
    )
    prepare = _one_orbit if isinstance(model, PEPSOpenRotated) else _one_site
    kernel = site_overlaps(prepare, environments, states, used, double)
    kernel = kernel - p @ kernel - (kernel @ p)[:, None] + p @ kernel @ p
    kernel = metric = root[:, None] * kernel * root
    kernel = kernel + diag_shift * jnp.eye(n)
    if proj_reg is not None:
        kernel = kernel + proj_reg * jnp.outer(root, root)

    local_energies = local_energies.reshape(-1)
    if clip is not None:
        local_energies = _clip(local_energies, clip, p)
    rhs = 2 * root * (local_energies - p @ local_energies)

    if momentum is not None:
        rhs = rhs - momentum * push(old_updates)
    penalty_change, scale = 0, 1
    if cancellation:
        # (S + shift) x = F + g has the solution x = g / shift + y, (S + shift) y = F - S g / shift.
        full, back = jax.vjp(
            lambda p: model.apply({"params": p}, method=model.site_tensors), parameters
        )
        (grown,) = back(full / site_norms(full) ** 2)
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


def _derivative_maps(model, parameters, environments, samples, p):
    r"""The derivatives :math:`O_{\sigma k}` of the samples as linear maps, without a matrix.

    Args:
        p: the weights of the samples, with sum one.

    Returns:
        push: the change :math:`\sqrt{p_\sigma} \sum_k (O - \langle O \rangle)_{\sigma k} v_k` along ``v``.
        pull: the parameters :math:`\sum_\sigma O^*_{\sigma k} c_\sigma` for the coefficients ``c``, or the
            same with the squares :math:`|O_{\sigma k}|^2`.
        block_solver: a function of the shift ``a``. It returns the linear map :math:`(B + a)^{-1}`, where
            ``B`` has only the elements of the metric within one tensor and one state.
        states, used, double: the arguments of ``site_overlaps``.
    """
    qn = model.labels(samples)
    n, L = qn.shape[:2]
    shared = isinstance(model, PEPSOpenRotated)
    # The other tensors are rotated copies.
    own = slice(L // 2 if shared else None)

    def build(parameters):
        tensors = model.apply({"params": parameters}, method=model.site_tensors)
        return split_sites(tensors[own, own], L)

    def split_states(qn):
        return split_sites(_fold(qn[:, :, None]) if shared else qn, L, bonds=False)

    # The tensors are an affine function of the parameters: a fixed offset, a permutation and padding.
    tensors, to_parameters = jax.vjp(build, parameters)
    _, used = jax.jvp(build, (parameters,), (jax.tree.map(jnp.ones_like, parameters),))
    used = [a.real.astype(environments[0].real.dtype) for a in used]
    double = jnp.result_type(tensors[0].dtype, jnp.float64)
    states = jax.vmap(split_states)(qn)
    root = jnp.sqrt(p)

    def push(update):
        _, new = jax.jvp(build, (parameters,), (update,))

        def overlaps(E, states, new):
            def add(total, x):
                product = E[:, x].astype(double) * new[x][states[:, x]]
                return total + jnp.sum(product.reshape(n, -1), axis=1), None

            return jax.lax.scan(add, jnp.zeros(n, double), jnp.arange(len(new)))[0]

        change = sum(map(overlaps, environments, states, new, strict=True))
        return root * (change - p @ change)

    def pull(coefficients, squares=False):
        def collect(E, states, tensor):
            def at_site(x):
                bonds = tensor.shape[2:]
                weighted = E[:, x].astype(double).conj().reshape(n, -1)
                if squares:
                    weighted = jnp.abs(weighted) ** 2
                weighted = (weighted * coefficients[:, None]).reshape(-1, *bonds)
                return jax.ops.segment_sum(
                    weighted, states[:, x].reshape(-1), tensor.shape[1]
                )

            return jax.lax.map(at_site, jnp.arange(len(tensor))).astype(tensor.dtype)

        # The transpose of a permutation with padding is its inverse on the used entries.
        out = tuple(map(collect, environments, states, tensors, strict=True))
        return to_parameters(out)[0]

    def block_solver(shift):
        # A state often occurs in a part of the samples only. On several devices, picking these would
        # gather them.
        devices = jax.sharding.get_abstract_mesh().shape.get("S", 1)
        fractions = (1,) if devices > 1 else (5 / 16, 9 / 16, 1)
        widths = [math.ceil(n * fraction) for fraction in fractions]

        def invert(E, states, used):
            sites, d = used.shape[:2]

            def at(index):
                x, state = index
                selected = (states[:, x] == state).reshape(n, -1)
                inside = jnp.any(selected, axis=1)
                order = jnp.argsort(~inside)

                def lower_block(width):
                    """The lower triangle of the block, from ``width`` samples with all in the state."""
                    # Even a reordering of all samples would gather them on several devices.
                    some = slice(None) if width == n else order[:width]
                    rows = jnp.einsum(
                        "nk,nkb->nb",
                        selected[some],
                        E[some, x].reshape(width, selected.shape[1], -1),
                        precision="highest",
                    )
                    rows = wide(rows) * used[x, state].reshape(-1)
                    # The variance within the state, and that due to the other samples, whose rows are zero.
                    # Both are positive, while a difference of two products can lose this.
                    weights = jnp.where(inside[some], p[some], 0)
                    share = jnp.sum(weights)
                    mean = jnp.sum(rows * weights[:, None], axis=0)
                    mean = mean / jnp.maximum(share, jnp.finfo(share.dtype).tiny)
                    rows = rows - mean.astype(rows.dtype)
                    rows = rows * jnp.sqrt(weights)[:, None].astype(rows.real.dtype)
                    within = lower_product(rows.conj().T).astype(double)
                    return within + share * (1 - share) * jnp.outer(mean.conj(), mean)

                case = jnp.sum(jnp.sum(inside) > jnp.array(widths[:-1], int))
                block = jax.lax.switch(case, [partial(lower_block, w) for w in widths])
                eye = jnp.eye(len(block), dtype=double)
                factor = jnp.linalg.cholesky(
                    block + shift * eye, symmetrize_input=False
                )
                # The inverse of the block would need a second triangular solution.
                inverse = jax.lax.linalg.triangular_solve(
                    factor, eye, left_side=True, lower=True
                )
                return inverse.astype(wide(E[:0]).dtype)

            index = jnp.indices((sites, d)).reshape(2, -1)
            blocks = jax.lax.map(at, tuple(index))
            return blocks.reshape(sites, d, *blocks.shape[1:])

        inverse = tuple(map(invert, environments, states, used))

        def solve(v):
            _, change = jax.jvp(build, (parameters,), (v,))

            def apply(blocks, change):
                flat = change.reshape(*blocks.shape[:3]).astype(blocks.dtype)
                half = jnp.einsum("xsab,xsb->xsa", blocks, flat, precision="highest")
                # The conjugate of the vectors, since that of the blocks would copy them.
                out = jnp.einsum(
                    "xsba,xsb->xsa", blocks, half.conj(), precision="highest"
                ).conj()
                return out.reshape(change.shape).astype(change.dtype)

            return to_parameters(tuple(map(apply, inverse, change)))[0]

        return solve

    return push, pull, block_solver, states, used, double


@partial(jax.jit, static_argnames=("model", "max_steps", "preconditioner"))
def sampled_cg(
    model,
    local_energies,
    environments,
    parameters,
    samples,
    *,
    diag_shift,
    tol,
    max_steps=1000,
    weights=None,
    start=None,
    preconditioner="diagonal",
):
    """The update of ``sampled_srt`` from conjugate gradients in the space of the parameters.

    The memory grows linearly with the number of samples, which can exceed that of the parameters. For a
    purification of 4x4 spins with ``D = 8``, 98304 samples and a shift of 1e-6, a tolerance of 1e-3 took
    2.8 s on one A100, and the error of the update in the norm of the metric was 2 %. In a time evolution
    such errors accumulate, less so if ``start`` is the last update.

    Args:
        tol: norm of the residual at which to stop, relative to the force.
        max_steps: number of steps after which the solution is returned as it is.
        start: first guess of the update, by default zero.
        preconditioner: ``"diagonal"`` divides by the diagonal of the metric. ``"blocks"`` inverts the part
            of the metric within every tensor and state, matrices of up to ``D**4`` rows. For the same
            purification, cooled to beta 3 and with 32768 samples, a tolerance of 1e-4 from the last solution
            then took 178 steps instead of 524. Computing the blocks took 0.6 s, and they filled 1 GB.

    Returns:
        The update, and the norm of its residual relative to the force. It is above ``tol`` if ``max_steps``
        were too few.
    """
    n = len(samples)
    p = jnp.full(n, 1 / n) if weights is None else weights / jnp.sum(weights)
    root = jnp.sqrt(p)
    push, pull, block_solver, *_ = _derivative_maps(
        model, parameters, environments, samples, p
    )

    def centered(coefficients):
        return pull(root * coefficients - p * (root @ coefficients))

    local_energies = local_energies.reshape(-1)
    force = 2 * root * (local_energies - p @ local_energies)
    if not jnp.iscomplexobj(environments[0]):
        force = force.real

    def metric(v):
        return jax.tree.map(lambda a, b: a + diag_shift * b, centered(push(v)), v)

    if preconditioner == "blocks":
        precondition = block_solver(diag_shift)
    elif preconditioner == "diagonal":
        # Sites that share a tensor add to the squares of its derivatives, so this is only an estimate.
        diagonal = jax.tree.map(
            lambda square, mean: (
                jnp.maximum(square.real - jnp.abs(mean) ** 2, 0) + diag_shift
            ),
            pull(p, squares=True),
            pull(p),
        )

        def precondition(v):
            return jax.tree.map(jnp.divide, v, diagonal)

    else:
        raise ValueError('preconditioner must be "diagonal" or "blocks".')
    target = centered(force)
    update, _ = jax.scipy.sparse.linalg.cg(
        metric, target, x0=start, tol=tol, maxiter=max_steps, M=precondition
    )
    left = jax.tree.map(jnp.subtract, target, metric(update))
    return update, optax.tree.norm(left) / optax.tree.norm(target)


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


def _fold(array):
    """A quantity of the sites, in the frame of the upper left one of the four that share a tensor.

    Args:
        array: (L, L, 1, *bonds), or (L, L, 1) without bonds.

    Returns:
        (L / 2, L / 2, 4, *bonds).
    """
    half = len(array) // 2
    turn = rotate if array.ndim > 3 else jnp.rot90
    folded = []
    for _ in range(4):
        folded.append(array[:half, :half])
        array = turn(array)
    return jnp.concatenate(folded, 2)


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
        max_change: bound the root mean square change of :math:`\ln\psi` per unit of the learning rate. It
            applies to every part of the force on its own.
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
        """The local values of the loss, and those whose covariance with the derivatives is the force.

        The last result lists the parts of the force that only some samples give, each as the indices of these
        samples, their local values and their weights.
        """
        return local_energies, local_energies, []

    def _update_statistics(self, values, weights):
        """The statistics of this step, and the moving average that ``VMC_SR`` logs next to them.

        With weights, the variance and ``R_hat`` of the moving average are those of the reweighted values, not
        of the local values.
        """
        self._loss_stats = weighted_statistics(values, weights)
        decay = self._mcmc_convergence_diagnostics_ema_decay
        if decay is None:
            return
        old = self._loss_stats_online
        self._loss_stats_online = online_statistics(
            _reweighted(values, weights),
            old_estimator=None if old is None or old.n_samples == 0 else old,
            decay=decay,
            max_lag=_MCMC_DIAGNOSTICS_MAX_LAG,
        )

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
        values, local_energies, parts = self._local_loss(
            samples, local_energies, weights
        )
        self._update_statistics(values, weights)

        def now(value):
            return value(self.step_count) if callable(value) else value

        solve = partial(
            sampled_srt,
            state.model,
            parameters=state.parameters,
            diag_shift=now(self.diag_shift),
            solver_fn=self._linear_solver,
            proj_reg=now(self.proj_reg),
            clip=self._clip,
            max_change=self._max_change,
        )
        self._dp, old_updates, self.info = solve(
            local_energies,
            environments,
            samples=samples,
            momentum=now(self.momentum),
            old_updates=self._old_updates,
            weights=weights,
            cancellation=self._cancellation,
        )
        # The metric of the same samples bounds what their noise can do. In the metric of all samples their
        # large weights would spoil the update.
        for chosen, values, share in parts:
            environments_of_part = tuple(a[chosen] for a in environments)
            update, *_ = solve(
                values, environments_of_part, samples=samples[chosen], weights=share
            )
            self._dp = jax.tree.map(jnp.add, self._dp, update)
        self._old_updates = None if old_updates is None else self._dp
        return self._loss_stats, self._dp
