"""Compatibility for models that return amplitudes instead of their logarithms.

New log-amplitude models use nk.sampler.MetropolisSampler directly. For legacy
inputs, change only the model passed to the NetKet reset and transition hooks.
"""

import jax.numpy as jnp
from netket import sampler as nks
from netket.jax import HashablePartial
from netket.utils import get_afun_if_module, wrap_afun


def _log_abs(apply, variables, samples):
    return jnp.log(jnp.abs(apply(variables, samples)))


def _log_model(machine):
    return HashablePartial(_log_abs, get_afun_if_module(machine))


class MetropolisSamplerPsi(nks.MetropolisSampler):
    """Use NetKet's acceptance, chain batching and diagnostics for raw amplitudes."""

    def log_pdf(self, model):
        return super().log_pdf(_log_model(model))

    def _reset(self, machine, parameters, state):
        return super()._reset(wrap_afun(_log_model(machine)), parameters, state)

    def _sample_next(self, machine, parameters, state):
        return super()._sample_next(wrap_afun(_log_model(machine)), parameters, state)


def MetropolisLocal(hilbert, **kwargs):
    return MetropolisSamplerPsi(hilbert, nks.rules.LocalRule(), **kwargs)


def MetropolisExchange(hilbert, *, clusters=None, graph=None, d_max=1, **kwargs):
    rule = nks.rules.ExchangeRule(clusters=clusters, graph=graph, d_max=d_max)
    return MetropolisSamplerPsi(hilbert, rule, **kwargs)


def MetropolisHamiltonian(hilbert, hamiltonian, **kwargs):
    return MetropolisSamplerPsi(
        hilbert, nks.rules.HamiltonianRule(hamiltonian), **kwargs
    )
