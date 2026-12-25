"""Renyi-2 free energy of a purified PEPS, minimized with stochastic reconfiguration."""

from functools import partial

import jax
import jax.numpy as jnp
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
    :math:`S_2 = -\ln` of its mean.

    Args:
        hamiltonian: acts on the spins, as an operator on the joint states.
        beta: the inverse temperature, or a function of the step.
        ancilla: number of ancilla states of a site.
        purity_chi: bond dimension of the boundary for the purity, see
            ``netketx.peps.log_density_times_purification``. The purity takes most of the time.
        trace_chi: bond dimension of the boundary for the trace, by default ``4 * D**2``.
        purity_impl: ``"triton"`` is faster on a GPU, but wrong at high entropy, see
            ``netketx.peps.log_density_times_purification``.
        check_chi: a larger ``purity_chi`` for a test of the truncation, for example twice as large. The log
            then contains ``EntropyError``, by how much the truncation makes the entropy too large. The
            optimization can follow this error: the loss then falls below its minimum and the state is
            lost. Stop when the error is no longer small, and set ``cancellation`` or a larger
            ``purity_chi``.
        check_samples: number of samples for this test.
        balance: see ``VMC_SR_PEPS``. Without it the ends of the bonds drift apart and the steps become
            unstable. With it they can still be too large: watch the loss, above all at low temperature,
            and reduce the learning rate or set ``max_change``.
    """

    _beta: object = struct.field(pytree_node=False, serialize=False)
    _ancilla: int = struct.field(pytree_node=False, serialize=False)
    _purity_chi: int = struct.field(pytree_node=False, serialize=False)
    _trace_chi: int = struct.field(pytree_node=False, serialize=False)
    _purity_impl: str = struct.field(pytree_node=False, serialize=False)
    _check_chi: int | None = struct.field(pytree_node=False, serialize=False)
    _check_samples: int = struct.field(pytree_node=False, serialize=False)
    _additional: dict = struct.field(serialize=False, default_factory=dict)

    def __init__(
        self,
        hamiltonian,
        optimizer,
        *,
        beta,
        ancilla,
        purity_chi,
        trace_chi=None,
        purity_impl="auto",
        check_chi=None,
        check_samples=128,
        balance=2,
        **kwargs,
    ):
        super().__init__(hamiltonian, optimizer, balance=balance, **kwargs)
        self._loss_name = "FreeEnergy"
        self._beta = beta
        self._ancilla = ancilla
        self._purity_chi = purity_chi
        self._purity_impl = purity_impl
        self._check_chi = check_chi
        self._check_samples = check_samples
        self._trace_chi = trace_chi or 4 * self.state.model.bond_dim**2

    def _local_loss(self, samples, local_energies, weights):
        state = self.state
        beta = self._beta(self.step_count) if callable(self._beta) else self._beta
        estimate = partial(
            purity_estimators,
            state.model,
            state.parameters,
            ancilla=self._ancilla,
            trace_chi=self._trace_chi,
            impl=self._purity_impl,
        )
        chunk_size = self.chunk_size_bwd
        purities = estimate(samples, chi=self._purity_chi, chunk_size=chunk_size)
        purities = purities.reshape(local_energies.shape)
        purity = weighted_statistics(purities, weights)
        mean = purity.mean.real
        energy = weighted_statistics(local_energies, weights)
        self._additional = {"Energy": energy, "Purity": purity}
        if self._check_chi is not None:
            few = slice(self._check_samples)
            # The memory of a sample grows with the square of the bond dimension.
            growth = (self._check_chi / self._purity_chi) ** 2
            better = estimate(
                samples[few],
                chi=self._check_chi,
                chunk_size=chunk_size and max(1, int(chunk_size / growth)),
            )
            p = jnp.ones(len(better)) if weights is None else weights[few]
            ratio = (p @ better) / (p @ purities.ravel()[few])
            self._additional["EntropyError"] = jnp.log(ratio.real)
        relative = purities / mean
        # The first-order change of ln(purity) with the samples gives the error of the entropy.
        loss = beta * local_energies.real + jnp.log(mean) + relative.real - 1
        force = beta * local_energies + 2 * relative
        return weighted_statistics(loss, weights), force

    def _log_additional_data(self, log_dict):
        super()._log_additional_data(log_dict)
        log_dict.update(self._additional)
