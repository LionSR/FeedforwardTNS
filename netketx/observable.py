"""Observables of density operators that are not operators, as in ``netket.observable``.

Measure them with ``state.expect``, differentiate them with ``state.expect_and_grad``,
log them with ``driver.run(obs=...)`` and minimize them with ``netketx.VMC_Renyi``.
The order n of the Rényi entropy Sₙ = log(tr ρⁿ)/(1 - n) is that of the state.
"""

from abc import abstractmethod

import jax.numpy as jnp
from netket.observable import AbstractObservable
from netket.operator import AbstractOperator
from netket.stats import Stats

__all__ = ["FreeEnergy", "RenyiEntropy", "TargetEnergy"]


class RenyiEntropy(AbstractObservable):
    """The Rényi entropy Sₙ of a density operator, in nats."""


class EnergyEntropyObservable(AbstractObservable):
    """A function of the energy of ``hamiltonian`` and of the Rényi entropy."""

    def __init__(self, hamiltonian: AbstractOperator):
        super().__init__(hamiltonian.hilbert)
        self._hamiltonian = hamiltonian.collect()

    @property
    def hamiltonian(self) -> AbstractOperator:
        return self._hamiltonian

    @abstractmethod
    def from_stats(self, energy: Stats, entropy: Stats) -> Stats:
        """This observable from separate estimates of the energy and the entropy."""


class FreeEnergy(EnergyEntropyObservable):
    """The Rényi free energy beta * E - Sₙ; for beta = 0 it is -Sₙ."""

    def __init__(self, hamiltonian: AbstractOperator, beta: float):
        super().__init__(hamiltonian)
        self._beta = beta

    @property
    def beta(self) -> float:
        """The inverse temperature."""
        return self._beta

    def from_stats(self, energy: Stats, entropy: Stats) -> Stats:
        return _combine(self.beta * energy.mean, self.beta, energy, entropy)

    def __repr__(self):
        return f"FreeEnergy(hamiltonian={self.hamiltonian}, beta={self.beta})"


class TargetEnergy(EnergyEntropyObservable):
    """lamda² (E - energy)² / 2 - Sₙ: the maximal entropy at a given total energy."""

    def __init__(self, hamiltonian: AbstractOperator, energy: float, lamda: float):
        super().__init__(hamiltonian)
        self._energy = energy
        self._lamda = lamda

    @property
    def energy(self) -> float:
        """The total energy to reach."""
        return self._energy

    @property
    def lamda(self) -> float:
        return self._lamda

    def from_stats(self, energy: Stats, entropy: Stats) -> Stats:
        delta = energy.mean.real - self.energy
        slope = self.lamda**2 * delta
        return _combine(slope * delta / 2, slope, energy, entropy)

    def __repr__(self):
        return (
            f"TargetEnergy(hamiltonian={self.hamiltonian}, energy={self.energy}, "
            f"lamda={self.lamda})"
        )


def _combine(energy_term, slope, energy, entropy):
    # First-order errors: marginal Stats lack the energy-entropy covariance.
    return Stats(
        mean=jnp.real(energy_term - entropy.mean),
        error_of_mean=jnp.hypot(slope * energy.error_of_mean, entropy.error_of_mean),
    )
