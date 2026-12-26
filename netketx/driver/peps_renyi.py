"""Renyi-2 free energy of a purified PEPS, minimized with stochastic reconfiguration."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from netket.utils import struct

from netketx._batch import in_chunks
from netketx.peps import log_density_times_purification, log_trace

from .peps_sr import VMC_SR_PEPS, sampled_log_amplitudes, weighted_statistics


@partial(
    jax.jit,
    static_argnames=("model", "ancilla", "chi", "trace_chi", "impl", "chunk_size"),
)
def purity_estimators(
    model, parameters, samples, *, ancilla, chi, trace_chi, impl="auto", chunk_size=None
):
    r"""Values whose mean over :math:`|\Psi|^2` is :math:`\mathrm{tr} \rho^2` of the normalized state.

    Args:
        model: an open PEPS whose site state is ``s * ancilla + k``.
        chi, trace_chi: bond dimensions of the boundaries for the purity and for the trace.
        impl: see ``netketx.peps.log_density_times_purification``.
    """
    tensors = model.apply({"params": parameters}, method=model.site_tensors)
    L, _, states, *bonds = tensors.shape
    tensors = tensors.reshape(L, L, states // ancilla, ancilla, *bonds)
    tensors = jnp.moveaxis(tensors, 3, -1)
    # The error of single precision is far below that of the truncation.
    single = jnp.complex64 if jnp.iscomplexobj(tensors) else jnp.float32

    def applied(tensors, states):
        return log_density_times_purification(tensors, states, chi, impl)

    log_applied = in_chunks(applied, (False, True), chunk_size)(
        tensors.astype(single), model.labels(samples)
    )
    log_values = sampled_log_amplitudes(
        model, parameters, samples, chunk_size=chunk_size
    )
    values = jnp.exp(log_applied - log_values - log_trace(tensors, trace_chi))
    return values if jnp.iscomplexobj(tensors) else values.real


@partial(jax.jit, static_argnames="count")
def choose_samples(key, sizes, count):
    """Choose ``count`` different samples, with a chance in proportion to their positive ``sizes``.

    A sum over all samples follows from the chosen ones, each divided by its chance. The largest samples have
    the chance 1: a few of them carry most of the variance, and a uniform choice would scale them up.

    Returns:
        The indices of the chosen samples, and the chance that each of them had.
    """
    # More points than samples would all fall on the last one.
    count = min(count, len(sizes))
    # The floor bounds the factor by which a sample of small size can be scaled up.
    sizes = sizes + 0.2 * jnp.mean(sizes)
    chances = jnp.zeros_like(sizes)
    for _ in range(20):
        certain = chances >= 1
        rest = jnp.where(certain, 0, sizes)
        chances = (count - jnp.sum(certain)) * rest / jnp.sum(rest)
        chances = jnp.where(certain, 1, chances)
    chances = jnp.minimum(chances, 1)
    # Points at distance one on the line of all chances never fall twice on the same sample.
    points = jax.random.uniform(key) + jnp.arange(count)
    chosen = jnp.searchsorted(jnp.cumsum(chances), points, side="right")
    chosen = jnp.minimum(chosen, len(sizes) - 1)
    return chosen, chances[chosen]


class VMC_Renyi_PEPS(VMC_SR_PEPS):
    r"""``VMC_SR_PEPS`` for the free energy :math:`\beta E - S_2` of a purified PEPS.

    The state :math:`\Psi(s, k)` of spins ``s`` and ancillas ``k`` is an ordinary PEPS whose site state is
    ``s * ancilla + k``, and :math:`\rho = \Psi \Psi^\dagger` is positive for all parameters. With the
    local energies :math:`e` and :math:`f = (\rho \Psi) / \Psi`, the free energy changes as the energy of
    the local values

    .. math::

        \beta e + 2 f / \langle f \rangle

    would. They are constant at the minimum over all states, so the noise of the force vanishes there.
    ``clip`` acts on them.

    Sample with ``MetropolisPEPS(..., machine_pow=1)``, which visits the zeros of :math:`\Psi` more often.
    After 400 steps for 4x4 spins with ``beta = 2`` and ``D = 3`` the loss had come half of the way from the
    pure ground state to the minimum over all states, and a quarter of it with the default power of 2.

    The loss is :math:`\beta E - S_2`. The log also contains ``Energy``, and ``Purity`` with
    :math:`S_2 = -\ln` of its mean. With several values of ``purity_chi`` it contains ``EntropyError``, the
    entropy with the last but one minus that with the last. The optimization can follow the error of the
    truncation: the loss then falls below its minimum and the state is lost. Stop when ``EntropyError`` is no
    longer small, and set ``cancellation`` or add a larger ``purity_chi``.

    Args:
        hamiltonian: acts on the spins, as an operator on the joint states.
        beta: the inverse temperature, or a function of the step.
        ancilla: number of ancilla states of a site.
        purity_chi: bond dimension of the boundary for the purity, see
            ``netketx.peps.log_density_times_purification``. The purity takes most of the time. With
            increasing values, for example ``(32, 64, 128)``, all samples get :math:`f` with the first one,
            and a few from ``choose_samples`` give the change from each value to the next. The averages are
            those of the last value, for a fraction of its cost. Each change is a part of the force that is
            solved for with its own samples. This biases the update a little, as a small number of samples does
            in any reconfiguration, but its noise is much smaller than with one solution for all parts.
        purity_samples: the number of samples for every value of ``purity_chi`` but the first, each a multiple
            of the number of devices. If a value changes much from the one before it and has few samples,
            the state is lost while the loss still looks good. For 4x4 spins with ``beta = 2``, ``D = 6`` and 8192 samples, 100 steps with
            ``(32, 64, 128)`` and ``(1024, 128)`` lowered the exact free energy by 0.014, and 200 steps with
            ``(32, 96)`` and 256 raised it by 0.055.
            For ``D = 8``, 25 steps with ``(32, 64, 128)`` and ``(1024, 256)`` took a third of the time of
            ``(64, 128)`` and 1024, and the exact free energies differed by 0.005.
        trace_chi: bond dimension of the boundary for the trace, by default ``4 * D**2``.
        purity_impl: ``"triton"`` is faster on a GPU, but wrong at high entropy, see
            ``netketx.peps.log_density_times_purification``.
        balance: see ``VMC_SR_PEPS``. Without it the ends of the bonds drift apart and the steps become
            unstable. With it they can still be too large: watch the loss, above all at low temperature,
            and reduce the learning rate or set ``max_change``.
    """

    _beta: object = struct.field(pytree_node=False, serialize=False)
    _ancilla: int = struct.field(pytree_node=False, serialize=False)
    _purity_chi: tuple = struct.field(pytree_node=False, serialize=False)
    _purity_samples: tuple = struct.field(pytree_node=False, serialize=False)
    _purity_impl: str = struct.field(pytree_node=False, serialize=False)
    _trace_chi: int = struct.field(pytree_node=False, serialize=False)
    _additional: dict = struct.field(serialize=False, default_factory=dict)

    def __init__(
        self,
        hamiltonian,
        optimizer,
        *,
        beta,
        ancilla,
        purity_chi,
        purity_samples=(),
        trace_chi=None,
        purity_impl="auto",
        balance=2,
        **kwargs,
    ):
        super().__init__(hamiltonian, optimizer, balance=balance, **kwargs)
        self._loss_name = "FreeEnergy"
        self._beta = beta
        self._ancilla = ancilla
        self._purity_chi = tuple(np.atleast_1d(purity_chi).tolist())
        self._purity_samples = tuple(np.atleast_1d(purity_samples).tolist())
        if len(self._purity_chi) != len(self._purity_samples) + 1:
            raise ValueError("Every purity_chi but the first needs its purity_samples.")
        self._purity_impl = purity_impl
        self._trace_chi = trace_chi or 4 * self.state.model.bond_dim**2

    def _purities(self, samples, weights):
        """The local values of the purity, for the averages and for the force.

        Returns:
            The values whose average is the purity, their part that varies as with the first ``purity_chi``,
            the parts from the other ones as in ``_local_loss``, and the change of the logarithm of the purity
            at the last one, or None.
        """
        chi, *larger = self._purity_chi

        def estimate(samples, chi):
            chunk_size = self.chunk_size_bwd
            if chunk_size is not None:
                # The memory of a sample grows with the square of the bond dimension.
                chunk_size = max(1, int(chunk_size * (self._purity_chi[0] / chi) ** 2))
            return purity_estimators(
                self.state.model,
                self.state.parameters,
                samples,
                ancilla=self._ancilla,
                chi=chi,
                trace_chi=self._trace_chi,
                impl=self._purity_impl,
                chunk_size=chunk_size,
            )

        values = estimate(samples, chi)
        p = jnp.ones(len(values)) if weights is None else weights
        key, first, change = jax.random.key(self.step_count), values, None
        common, parts = values, []
        for chi_fine, count in zip(larger, self._purity_samples, strict=True):
            key, now = jax.random.split(key)
            chosen, chance = choose_samples(now, p * jnp.abs(first), count)
            coarse = (
                first[chosen]
                if chi == self._purity_chi[0]
                else estimate(samples[chosen], chi)
            )
            fine = estimate(samples[chosen], chi_fine)
            # Most of the error is a common factor, which few samples give for all of them.
            share = p[chosen] / chance
            factor = (share @ fine) / (share @ coarse)
            rest = fine - factor * coarse
            values = (factor * values).at[chosen].add(rest / chance)
            common = factor * common
            parts = [(i, factor * part, w) for i, part, w in parts]
            parts.append((chosen, rest, share))
            change = jnp.log((share @ fine).real / (share @ coarse).real)
            chi = chi_fine
        return values, common, parts, change

    def _local_loss(self, samples, local_energies, weights):
        beta = self._beta(self.step_count) if callable(self._beta) else self._beta
        purities, common, parts, change = self._purities(samples, weights)
        purities = purities.reshape(local_energies.shape)
        purity = weighted_statistics(purities, weights)
        mean = purity.mean.real
        energy = weighted_statistics(local_energies, weights)
        self._additional = {"Energy": energy, "Purity": purity}
        if change is not None:
            self._additional["EntropyError"] = change
        relative = purities / mean
        # The first-order change of ln(purity) with the samples gives the error of the entropy.
        loss = beta * local_energies.real + jnp.log(mean) + relative.real - 1
        force = beta * local_energies + 2 * common.reshape(loss.shape) / mean
        parts = [(chosen, 2 * part / mean, share) for chosen, part, share in parts]
        return weighted_statistics(loss, weights), force, parts

    def _log_additional_data(self, log_dict):
        super()._log_additional_data(log_dict)
        log_dict.update(self._additional)
