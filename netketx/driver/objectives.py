"""What ``VMC_Renyi`` minimizes, as immutable values.

An objective needs two methods, so a new estimator is a new class and not a new mode
of the driver:

``gradient(state, hamiltonian)``
    returns the energy statistics (or None) and the gradient of the loss;
``value(energy, entropy)``
    returns the loss from both statistics.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Energy:
    """The energy E = tr(ρH)."""

    def gradient(self, state, hamiltonian):
        return state.expect_and_grad_operator(hamiltonian)

    def value(self, energy, entropy):
        return energy


@dataclass(frozen=True)
class NegativeEntropy:
    """-Sₙ, whose minimum is the state of maximal entropy."""

    def gradient(self, state, hamiltonian):
        return None, state.entropy_grad()

    def value(self, energy, entropy):
        return -entropy.mean.real


@dataclass(frozen=True)
class FreeEnergy:
    """beta * E - Sₙ."""

    beta: float

    def gradient(self, state, hamiltonian):
        return state.free_energy_and_grad(hamiltonian, self.beta)

    def value(self, energy, entropy):
        return (self.beta * energy.mean - entropy.mean).real


@dataclass(frozen=True)
class TargetEnergy:
    """lamda² (E - energy)² / 2 - Sₙ: the maximal entropy at a given total energy."""

    lamda: float
    energy: float

    def gradient(self, state, hamiltonian):
        return state.finite_energy_and_grad(hamiltonian, self.energy, self.lamda)

    def value(self, energy, entropy):
        delta = energy.mean - self.energy
        return (self.lamda**2 * delta**2 / 2 - entropy.mean).real
