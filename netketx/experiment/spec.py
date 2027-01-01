"""What an experiment optimizes, how it samples and steps, and where it starts."""

from functools import partial
from typing import Literal

import jax.scipy as jsp
import netket as nk
import numpy as np
import optax
from msgspec.structs import replace

import netketx as nkx
from netketx.driver.renyi_sr import renyi_sr

from .ansatz import (
    MPDO,
    MPS,
    PEPDO,
    PEPS,
    AnyAnsatz,
    LiftedSBDO,
    LiftedSBS,
    LinesSBDO,
    LinesSBS,
    SnakeSBDO,
    SnakeSBS,
)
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

    def observable(self, ham):
        return nkx.observable.FreeEnergy(ham, self.beta)


class TargetEnergy(Objective):
    """Minimize λ²(E − N e)²/2 − S₂: the maximum-entropy state at energy density e."""

    lamda: float
    energy_density: float

    def observable(self, ham):
        energy = self.energy_density * ham.hilbert.size
        return nkx.observable.TargetEnergy(ham, energy, self.lamda)


class MinEnergy(Objective):
    """Minimize the energy of a density operator."""

    def observable(self, ham):
        return ham


class MaxEntropy(Objective):
    """Maximize the Rényi-2 entropy of a density operator."""

    def observable(self, ham):
        return nkx.observable.FreeEnergy(ham, beta=0)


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
        "sweep",
        "direct",
        "strings",
    ] = "local"
    """Proposal. For density operators with log amplitudes prefer ``replica``, the
    paired ket/bra moves of :func:`netketx.sampler.renyi_samplers`; it and
    custom-local and local-exchange apply to density operators only. ``sweep``
    applies to a PEPS or PEPDO with log amplitudes: heat-bath passes over the pairs of
    neighbours by :class:`netketx.sampler.MetropolisPEPS`, and local estimators that
    reuse the boundary environments, truncated at ``c * bond_dim``. ``direct`` draws
    independent samples of an open MPS or MPDO with log amplitudes, by
    :class:`netketx.sampler.DirectSampler`; ``chains`` then only groups them.
    ``strings`` applies to log amplitudes of an MPS,
    MPDO or string-bond state with matrices of its own on every string: passes of
    single-site moves, or of exchanges if the problem fixes ``total_sz``, by
    :class:`netketx.sampler.MetropolisStrings`. The moves, MinSR and the energies
    of a Hamiltonian without terms on more than two sites then reuse the partial
    products of every string."""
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

    def pure(self, hi, lattice, ham, *, log: bool, model=None):
        """The sampler of ψ(s); the direct rule reads the tensors of ``model``."""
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
            case "sweep":
                return nkx.sampler.MetropolisPEPS(hi, exchange=hi.constrained, **common)
            case "direct":
                return nkx.sampler.DirectSampler(model, **common)
            case "strings":
                graph = lattice if hi.constrained else None
                return nkx.sampler.MetropolisStrings(hi, graph=graph, **common)
            case rule:
                raise ValueError(f"The {rule} rule samples density operators only.")

    def mixed(self, hi, lattice, ham, *, log: bool, model=None):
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
            case "direct":
                direct = partial(nkx.sampler.DirectSampler, model, dtype=np.int8)
                q = direct(n_chains=q_args["n_chains"])
                p = direct(n_chains=p_args["n_chains"], diagonal=True)
            case "strings":
                graph = lattice if hi.constrained else None
                strings = partial(nkx.sampler.MetropolisStrings, graph=graph)
                q = strings(doubled, **q_args)
                p = strings(hi, diagonal_of=model, **p_args)
            case "sweep":
                q = nkx.sampler.MetropolisPEPS(
                    doubled, exchange=hi.constrained, **q_args
                )
                p = q.diagonal(model).replace(n_chains=p_args["n_chains"])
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


class _Descent(Choice):
    """The step size of every optimizer.

    The optimizers do not inherit from each other. If ``SR`` were an ``Adam``, the command line
    would take the default ``SR()`` for the choice ``optimizer:adam``.
    """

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
        return optax.sgd(self.rate)

    def preconditioner(self, *, log: bool, mixed: bool):
        return None


class Adam(_Descent):
    @property
    def transform(self):
        return optax.adam(self.rate)


class SGD(_Descent):
    """Plain gradient descent."""


class _Reconfiguration(_Descent):
    diag_shift: float = 0.01
    minsr: bool = False
    """Solve in sample space (MinSR, the neural tangent kernel); pure log states."""

    def _doubled(self):
        return nk.optimizer.SR(
            qgt=nkx.optimizer.qgt.QGTJacobianPyTree,
            holomorphic=False,
            diag_shift=self.diag_shift,
            solver=partial(jsp.sparse.linalg.cg, maxiter=1000, tol=1e-5),
        )


class SR(_Reconfiguration):
    """Stochastic reconfiguration: SGD preconditioned by the quantum geometric tensor.

    Log amplitudes use NetKet's ``VMC_SR`` for pure states and the paired
    two-distribution SR for density operators; raw amplitudes solve with CG.
    """

    def preconditioner(self, *, log, mixed):
        if log and mixed:
            return renyi_sr(self.diag_shift)
        return self._doubled()


class DoubledSR(_Reconfiguration):
    """SR of a density operator with the metric of its doubled chain |ρ̃(s, s')|².

    The metric is the covariance of ∂ log ρ̃(s, s'). It also takes complex
    parameters, which the paired metric of :class:`SR` refuses.
    """

    def preconditioner(self, *, log, mixed):
        return self._doubled()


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
            if (
                not isinstance(opt, SR | DoubledSR)
                or opt.decay is not None
                or opt.minsr
            ):
                raise ValueError("ImaginaryTime requires fixed-step SR without MinSR.")
            if not (0 < opt.lr < float("inf") and 0 < opt.diag_shift < float("inf")):
                raise ValueError(
                    "ImaginaryTime needs a finite, positive Δβ and SR diagonal shift."
                )
        if isinstance(self.start, Identity) and not self.ansatz.mixed:
            raise ValueError("Identity starts a density operator.")
        if isinstance(self.optimizer, DoubledSR) and not self.ansatz.mixed:
            raise ValueError("DoubledSR optimizes a density operator.")
        swept = self.amplitudes == "log" and (
            isinstance(self.ansatz, PEPS)
            or (isinstance(self.ansatz, PEPDO) and not self.ansatz.exact)
        )
        if self.sampling.rule == "sweep" and not swept:
            raise ValueError(
                "The sweep rule samples a PEPS or a truncated PEPDO with log amplitudes."
            )
        if self.sampling.rule == "direct" and not (
            isinstance(self.ansatz, MPS | MPDO)
            and self.amplitudes == "log"
            and not self.problem.pbc
            and self.problem.total_sz is None
        ):
            raise ValueError(
                "The direct rule samples an open MPS or MPDO with log amplitudes "
                "and no fixed total_sz."
            )
        strings = (
            MPS | LinesSBS | LiftedSBS | SnakeSBS
            | MPDO | LinesSBDO | LiftedSBDO | SnakeSBDO
        )  # fmt: skip
        if self.sampling.rule == "strings" and not (
            isinstance(self.ansatz, strings) and self.amplitudes == "log"
        ):
            raise ValueError(
                "The strings rule samples an MPS, an MPDO, or a string-bond state of "
                "lines or snakes, with log amplitudes."
            )

    @property
    def identity(self) -> Experiment:
        """The experiment up to its length: runs that differ only in steps coincide."""
        return replace(self, steps=0)
