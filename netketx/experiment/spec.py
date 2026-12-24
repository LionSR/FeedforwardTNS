"""What an experiment optimizes, how it samples and steps, and where it starts."""

from functools import partial
from typing import Literal

import jax.scipy as jsp
import netket as nk
import numpy as np
import optax
from msgspec.structs import replace

import netketx as nkx
from netketx.driver import objectives
from netketx.driver.renyi_sr import renyi_sr

from .ansatz import MPS, AnyAnsatz
from .config import Choice, Config
from .problems import AnyProblem, Ising


class Objective(Choice):
    """What the optimization minimizes."""


class GroundState(Objective):
    """Minimize the energy of a pure state."""


class ImaginaryTime(Objective):
    """Project exp(−Δβ H/2) ρ exp(−Δβ H/2); SR.lr is the fixed Δβ."""

    iterations: int = 2
    """Damped Gauss-Newton iterations per imaginary-time step."""
    matrix_free: bool = False
    """Use matrix-free conjugate gradients to save memory, at higher compute cost."""

    def __post_init__(self):
        if self.iterations < 1:
            raise ValueError("Use iterations >= 1.")


class Renyi(Objective):
    """Minimize the Rényi-2 free energy βE − S₂ of a density operator."""

    beta: float

    def renyi(self, n_sites: int):
        return objectives.FreeEnergy(self.beta)

    def free_energy(self, energy, entropy, n_sites):
        return _stats(
            self.beta * energy.mean - entropy.mean, self.beta, energy, entropy
        )


class TargetEnergy(Objective):
    """Minimize λ²(E − N e)²/2 − S₂: the maximum-entropy state at energy density e."""

    lamda: float
    energy_density: float

    def renyi(self, n_sites: int):
        return objectives.TargetEnergy(self.lamda, self.energy_density * n_sites)

    def free_energy(self, energy, entropy, n_sites):
        delta = energy.mean - self.energy_density * n_sites
        mean = self.lamda**2 * delta**2 / 2 - entropy.mean
        return _stats(mean, self.lamda**2 * delta, energy, entropy)


def _stats(mean, slope, energy, entropy) -> nk.stats.Stats:
    """First-order errors: marginal Stats lack the energy-entropy covariance."""
    error = np.hypot(slope * energy.error_of_mean, entropy.error_of_mean)
    return nk.stats.Stats(mean=mean, error_of_mean=error)


class MinEnergy(Objective):
    """Minimize the energy of a density operator."""

    def renyi(self, n_sites: int):
        return objectives.Energy()


class MaxEntropy(Objective):
    """Maximize the Rényi-2 entropy of a density operator."""

    def renyi(self, n_sites: int):
        return objectives.NegativeEntropy()


type AnyObjective = (
    GroundState | ImaginaryTime | Renyi | TargetEnergy | MinEnergy | MaxEntropy
)


class Sampling(Config):
    rule: Literal[
        "local",
        "exchange",
        "hamiltonian",
        "exact",
        "replica",
        "custom-local",
        "local-exchange",
    ] = "local"
    """Proposal. For density operators with log amplitudes prefer ``replica``, the
    paired ket/bra moves of :func:`netketx.sampler.renyi_samplers`; it and
    custom-local and local-exchange apply to density operators only."""
    diagonal_rule: Literal["same", "two-local", "hamiltonian"] = "same"
    """Proposal for the diagonal (s, s) chains of a density operator."""
    chains: int = 32
    samples: int = 4096
    diagonal_chains: int | None = None
    """Defaults to ``chains``."""
    diagonal_samples: int = 2048

    def _rule(self, lattice) -> str:
        # Exchange moves need a partner for every site.
        return "local" if self.rule == "exchange" and lattice.n_nodes % 2 else self.rule

    def pure(self, hi, lattice, ham, *, log: bool):
        s = nk.sampler if log else nkx.sampler
        common = dict(n_chains=self.chains, dtype=np.int8)
        match self._rule(lattice):
            case "exchange":
                return s.MetropolisExchange(hi, graph=lattice, d_max=2, **common)
            case "hamiltonian":
                return s.MetropolisHamiltonian(hi, hamiltonian=ham, **common)
            case "exact":
                return s.ExactSampler(hi, dtype=np.int8)
            case "local":
                return s.MetropolisLocal(hi, **common)
            case rule:
                raise ValueError(f"The {rule} rule samples density operators only.")

    def mixed(self, hi, lattice, ham, *, log: bool):
        """The sampler of ρ̃(s, s') on the doubled space and that of the diagonal."""
        s, rules = (nk.sampler if log else nkx.sampler), nkx.sampler.rules
        doubled = nk.hilbert.DoubledHilbert(hi)
        Metropolis = nk.sampler.MetropolisSampler if log else s.MetropolisSampler
        q_args = dict(n_chains=self.chains, dtype=np.int8, machine_pow=2)
        p_args = dict(
            n_chains=self.diagonal_chains or self.chains, dtype=np.int8, machine_pow=1
        )
        match self._rule(lattice):
            case "exchange":
                pair = rules.CustomExchangeRule(
                    graph=rules.DoubledGraphSym(lattice), d_max=2
                )
                q = Metropolis(doubled, rule=pair, **q_args)
                p = s.MetropolisExchange(hi, graph=lattice, d_max=2, **p_args)
            case "custom-local":
                q = Metropolis(doubled, rule=rules.CustomLocalRule(), **q_args)
                p = s.MetropolisLocal(hi, **p_args)
            case "hamiltonian":
                q = s.MetropolisHamiltonian(
                    doubled, hamiltonian=_doubled(ham, hi), **q_args
                )
                p = s.MetropolisHamiltonian(hi, hamiltonian=ham, **p_args)
            case "replica":
                if not log:
                    raise ValueError("Replica moves sample log amplitudes only.")
                q, p = nkx.sampler.renyi_samplers(hi, lattice, n_chains=self.chains)
                p = p.replace(n_chains=p_args["n_chains"])
            case "exact":
                q = s.ExactSampler(doubled, dtype=np.int8, machine_pow=2)
                p = s.ExactSampler(hi, dtype=np.int8, machine_pow=1)
            case "local-exchange":
                pair = rules.CustomLocalExchangeRule(
                    graph=rules.DoubledGraphSym(lattice), d_max=2
                )
                q = Metropolis(doubled, rule=pair, **q_args)
                single = rules.LocalExchangeRule(graph=lattice, d_max=2)
                p = Metropolis(hi, rule=single, **p_args)
            case _:
                q = s.MetropolisLocal(doubled, **q_args)
                p = s.MetropolisLocal(hi, **p_args)
        match self.diagonal_rule:
            case "two-local":
                p = Metropolis(hi, rule=rules.TwoLocalRule(), **p_args)
            case "hamiltonian":
                p = s.MetropolisHamiltonian(hi, hamiltonian=ham, **p_args)
        return q, p


def _doubled(ham, hi):
    """H on the ket half minus H^† on the bra half: moves that preserve ρ's support."""
    # Ising operators store couplings, not local terms.
    local = ham if hasattr(ham, "acting_on") else ham.to_local_operator()
    doubled = nk.hilbert.DoubledHilbert(hi)
    ket = nk.operator.LocalOperator(doubled, local.operators, local.acting_on)
    bra = nk.operator.LocalOperator(
        doubled,
        local.operators,
        [tuple(k + hi.size for k in c) for c in local.acting_on],
    )
    return ket - bra.H


class Adam(Choice):
    lr: float = 0.03
    decay: int | None = None
    """Warm up for decay/10 steps, then cosine-decay to lr/10 over ``decay`` steps."""

    @property
    def rate(self):
        if self.decay is None:
            return self.lr
        return optax.warmup_cosine_decay_schedule(
            init_value=self.lr / 10,
            peak_value=self.lr,
            warmup_steps=max(1, self.decay // 10),
            decay_steps=self.decay,
            end_value=self.lr / 10,
        )

    @property
    def transform(self) -> optax.GradientTransformation:
        return optax.adam(self.rate)

    def preconditioner(self, *, log: bool, mixed: bool):
        return None


class SGD(Adam):
    @property
    def transform(self):
        return optax.sgd(self.rate)


def _gradient_chunks(metric, state, **kwargs):
    """Build ``metric`` in ``chunk_size_grad`` chunks, not NetKet's ``chunk_size``."""
    chunk_size = getattr(state, "chunk_size_grad", None) or state.chunk_size
    return metric(state, chunk_size=chunk_size, **kwargs)


class SR(SGD):
    """Stochastic reconfiguration: SGD preconditioned by the quantum geometric tensor.

    Log amplitudes use NetKet's ``VMC_SR`` for pure states and the paired
    two-distribution SR for density operators; raw amplitudes solve with CG.
    """

    diag_shift: float = 0.01
    minsr: bool = False
    """Solve in sample space (MinSR, the neural tangent kernel); pure log states."""

    def preconditioner(self, *, log, mixed):
        if log and mixed:
            return renyi_sr(self.diag_shift)
        return self._doubled(log)

    def _doubled(self, log):
        metric = (nk if log else nkx).optimizer.qgt.QGTJacobianPyTree
        return nk.optimizer.SR(
            qgt=partial(_gradient_chunks, metric),
            holomorphic=False,
            diag_shift=self.diag_shift,
            solver=partial(jsp.sparse.linalg.cg, maxiter=1000, tol=1e-5),
        )


class DoubledSR(SR):
    """SR of a density operator with the metric of its doubled chain |ρ̃(s, s')|².

    The metric is the covariance of ∂ log ρ̃(s, s'). It also takes complex
    parameters, which the paired metric of :class:`SR` refuses.
    """

    def preconditioner(self, *, log, mixed):
        return self._doubled(log)


type Optimizer = Adam | SGD | SR | DoubledSR


class Fresh(Choice):
    """Random initial parameters."""


class Identity(Choice):
    """Start a density operator near the maximally mixed state."""


class FromRun(Choice):
    """Start from another run's checkpoint, embedded if that model is smaller."""

    run: str
    """A run directory or its id."""


type Start = Fresh | Identity | FromRun


class Resources(Config):
    """Chunk sizes and save cadence: they change cost, not results, so runs ignore them."""

    chunk_size: int | None = None
    auto_chunk: bool = False
    """Halve ``chunk_size`` and ``chunk_size_gradient`` until a step fits in memory."""
    chunk_size_gradient: int | None = None
    """Density operators, or where ``auto_chunk`` starts for any state: all samples if None."""
    chunk_size_entropy: int | None = None
    """Density operators only."""
    checkpoint_every: int = 50


class Experiment(Config):
    """One variational optimization; everything but ``steps`` fixes its run."""

    problem: AnyProblem = Ising()
    ansatz: AnyAnsatz = MPS()
    objective: AnyObjective = GroundState()
    sampling: Sampling = Sampling()
    optimizer: Optimizer = SR()
    start: Start = Fresh()
    amplitudes: Literal["log", "raw"] = "log"
    seed: int = 0
    steps: int = 100
    """Total optimization steps; raising it continues the run."""

    def __post_init__(self):
        if self.ansatz.mixed == isinstance(self.objective, GroundState):
            kind = "a density operator" if self.ansatz.mixed else "a pure state"
            raise ValueError(
                f"{type(self.objective).__name__} does not apply to {kind}."
            )
        if isinstance(self.objective, ImaginaryTime):
            if isinstance(self.start, Fresh):
                raise ValueError("ImaginaryTime needs an Identity or FromRun start.")
            opt = self.optimizer
            if not isinstance(opt, SR) or opt.decay is not None or opt.minsr:
                raise ValueError("ImaginaryTime requires fixed-step SR without MinSR.")
            if not (0 < opt.lr < float("inf") and 0 < opt.diag_shift < float("inf")):
                raise ValueError(
                    "ImaginaryTime needs a finite, positive Δβ and SR diagonal shift."
                )
        if isinstance(self.start, Identity) and not self.ansatz.mixed:
            raise ValueError("Identity starts a density operator.")
        if isinstance(self.optimizer, DoubledSR) and not self.ansatz.mixed:
            raise ValueError("DoubledSR optimizes a density operator.")

    @property
    def identity(self) -> Experiment:
        """The experiment up to its length: runs that differ only in steps coincide."""
        return replace(self, steps=0)
