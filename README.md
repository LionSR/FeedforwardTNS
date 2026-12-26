# Feedforward Tensor Network States Simulator

Variational ground and thermal states with feedforward tensor networks on NetKet. Python 3.14 or later. Start with [Usage](#usage).

## Scientific goal: finite-temperature backflow SBS

**At the same computational cost, does neural backflow improve a thermal string-bond state (SBS) over a bare SBS?** The targets are, in order, the 2D transverse-field Ising model, the 2D Heisenberg model and the square chiral spin liquid. Ground-state VMC provides a baseline; the main comparison is at finite temperature.

We purify the state as $\tilde\rho=\Psi\Psi^\dagger$ and normalize by its trace. The encoder reads the physical spin configuration only. This lets us sum over the auxiliary indices in each string contraction. Following [Lu, Giudice & Cirac](https://arxiv.org/abs/2401.14243v2), we minimize

$$
\mathcal F_R = \beta_R \operatorname{tr}(\rho H) + \ln\operatorname{tr}(\rho^2)
             = \beta_R E - S_2.
$$

The force uses diagonal and doubled samples. Effective stochastic reconfiguration pairs independent diagonal chains. A lower energy alone does not establish a lower thermal objective.

- [Ising study](https://github.com/LionSR/FeedforwardTNS/issues/13): compare bare, MLP and graph backflow at fixed $\beta_R$, reporting $\mathcal F_R$ per site with uncertainty and elapsed time. The [existing pilot](examples/spin_sbs/scaling/README.md) measured energy, not this comparison.
- Heisenberg model: repeat the comparison with the `Heisenberg` problem and the `BackflowSBDO` ansatz of the [experiment layer](#usage). No result is reported here yet.
- [Square chiral spin liquid](https://github.com/LionSR/FeedforwardTNS/issues/20): extend the comparison after validating complex purification gradients and the complex SR metric. This thermal calculation is not yet a demonstrated result.

[Scientific roadmap](https://github.com/LionSR/FeedforwardTNS/issues/8) · [Methods and reproducible commands](examples/spin_sbs/README.md)

## Shared notation

Use the [FlowNGS notation and basis conventions](https://github.com/LionSR/FlowNGS/blob/dbd7dffecab216a71e19b4db5f8f4fbaa49275d1/NOTATION.md) at the boundary between the two independent libraries. Spinful occupation vectors are ordered down then up. A doubled replica $(s,s')$ is not the Nambu operator $C=(c,c^\dagger)^T$. For cross-benchmarks, `energy` is per physical site, `mx` per site and `zz` per bond. Report $S_2=-\ln\mathcal P$ and $\mathcal P=\operatorname{tr}\rho^2$ separately from von Neumann entropy $S$; a common numeric value of $\beta_R$ and $\beta$ does not imply the same state.

## Table of Contents

1. [Description](#description)
2. [Supported Models](#supported-models)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Examples](#examples)

<a name="description"></a>

## Description

This project is a simulator for feedforward tensor networks, which are used to model the equilibrium states of quantum many-body systems. We use the variational principle to simulate the ground state and thermal states of a given many-body Hamiltonian. For ground state simulations, we use variational Monte Carlo (VMC) to optimize the variational parameters so as to minimize the energy. For thermal states, use projected imaginary-time evolution to prepare a Gibbs state, or minimize the Rényi-2 free energy for a distinct variational ensemble.

The simulator is written in Python and uses Jax, Flax, and the NetKet library. The simulator is designed to be efficient and easy to use, allowing users to quickly set up and run simulations of various tensor network architectures.

<a name="supported-models"></a>

### Supported Models

The supported models include the following shallow architectures:

- Matrix Product States (MPS) and Matrix Product Density Operators (MPDO)
- Entangled Plaquette States (EPS) and Entangled Plaquette Density Operators (EPDO)
- String-Bond States (SBD) and String-Bond Density Operators (SBDO)
- Restricted Boltzmann Machine States (RBM) and Restricted Boltzmann Machine Density Operators (Neural Density Operators)
- Jastrow wavefunctions (JWF) and Jastrow Density Operators (JDO)

And deep architectures:

- Feedforward Tensor Networks (FTN) and Feedforward Tensor Density Operators (FTDO)
- ...

<a name="installation"></a>

## Installation

Use Python 3.14 and the pinned NetKet development commit in [pyproject.toml](pyproject.toml). The pin tracks the 3.24 development line, not a released 3.24 wheel.

~~~sh
uv venv --python 3.14
source .venv/bin/activate
uv pip install -e '.[test,notebook]'
uv pip check
~~~

## Usage

An experiment is a tree of frozen [msgspec](https://jcristharif.com/msgspec/) structs, validated on construction and on loading: a problem, an ansatz, an objective, sampling, an optimizer and a start. Its run lives in `runs/<ansatz>-<problem>-<objective>-<hash>/`, where the hash covers every field except `steps`:

~~~python
from netketx.experiment import *

e = Experiment(
    problem=Heisenberg(L=4, dim=2),
    ansatz=MPDO(bond_dim=8),
    objective=Renyi(beta=0.4),
    sampling=Sampling(rule="replica"),
    optimizer=SR(lr=0.01),
    steps=500,
)
run = train(e)  # trains, checkpointing every 50 steps
run = train(replace(e, steps=1000))  # the same run, continued
hotter = train(replace(e, objective=Renyi(beta=0.5), start=FromRun(run=run.id)))
bigger = train(replace(e, ansatz=MPDO(bond_dim=16), start=FromRun(run=run.id)))
evaluate(run, samples=65536)  # writes evaluation.json
table(runs())  # a pandas DataFrame, one row per run
~~~

A start `FromRun` copies the other run's parameters, or embeds them when its model is smaller. `Identity()` starts a density operator near the maximally mixed state. Each run directory holds `experiment.json`, NetKet's `history.log`, `checkpoints/` (Orbax checkpoints of the driver, optimizer and variational state, behind NetKet's checkpointer interface) and `evaluation.json`. Log amplitudes are the default; `amplitudes="raw"` uses the raw-amplitude states. `BackflowSBS` and `BackflowSBDO` take any combination of string `patterns` (lines, diagonals, snakes, loops) and a `dense` or `graph` encoder, and grow in bond dimension like the other tensor networks. `Resources(auto_chunk=True)` lets NetKet's `AutoChunkSize` halve the chunk sizes until a step fits in memory, for pure states and density operators alike. A `PEPS` with `Sampling(rule="sweep")` samples by heat-bath passes over the lattice and measures local operators through reused boundary environments, instead of one full contraction per proposal and per connected configuration. The environments are truncated to `c * bond_dim` with their own scheme, so they agree with the amplitudes that the gradient differentiates only once `c` is large enough. An open `MPS` or `MPDO` with `Sampling(rule="direct")` draws independent samples in one pass over the chain, so nothing has to be thermalized or decorrelated; for an `MPDO`, `evaluate` then reports the exact Rényi-2 entropy. `Sampling(rule="strings")` is the fast choice for an `MPS`, an `MPDO` and the string-bond states of lines and snakes: moves, energies of one- and two-site terms and MinSR reuse the partial products of every string instead of contracting it again.

The command line takes the same tree from flags, a TOML or JSON file, or both. A file tags a field with `type` only where the class is a choice:

~~~sh
python -m netketx.experiment train problem:heisenberg --problem.L 4 --problem.dim 2 \
    ansatz:mpdo --ansatz.bond-dim 8 objective:renyi --objective.beta 0.4 --steps 500
python -m netketx.experiment train thermal.toml --steps 1000 --objective.beta 0.5
python -m netketx.experiment evaluate <hash> --samples 65536
python -m netketx.experiment runs
python -m netketx.experiment train --help
~~~

~~~toml
# thermal.toml
steps = 500

[problem]
type = "Heisenberg"
L = 4
dim = 2

[ansatz]
type = "MPDO"
bond_dim = 8

[objective]
type = "Renyi"
beta = 0.4

[sampling]
rule = "replica"
~~~

### Gibbs states by imaginary-time evolution

Adapted from [Nys, Denis & Carleo, Phys. Rev. B 109, 235120 (2024), Appendix B](https://doi.org/10.1103/PhysRevB.109.235120). The paper evolves a purification by $e^{-\Delta\beta H/2}$. Since our ansatz stores $\rho$ rather than its purification, we apply the corresponding two-sided evolution, $\rho \mapsto e^{-\Delta\beta H/2}\rho\,e^{-\Delta\beta H/2}$, up to normalization. Each step fits a first-order target using the normalized Hilbert–Schmidt overlap and raw matrix-element derivatives, including at zero entries. Starting from the identity gives $e^{-\beta H}/Z$ in the exact limit, not the Rényi-2 ensemble.

~~~python
from netketx.experiment import (
    Experiment,
    Identity,
    ImaginaryTime,
    Ising,
    MPDO,
    SR,
    train,
)

run = train(
    Experiment(
        problem=Ising(L=4),
        ansatz=MPDO(bond_dim=4, dtype="complex128"),  # float64 also works for real H
        objective=ImaginaryTime(),
        start=Identity(),
        optimizer=SR(lr=0.01, diag_shift=0.001),
        steps=20,  # β = 0.20 at the checkpoint
    )
)
~~~

Here `SR.lr` is the fixed $\Delta\beta$, not an optimizer learning rate. The history logs pre-update `Beta`; `evaluate(run)["beta"]` is the checkpoint value. For a `FromRun` start, these numbers are the inverse-temperature *increment* applied to the source state. `Identity()` is approximate for most ansatz configurations, so check both the initial state and convergence as $\Delta\beta$ is reduced at fixed final $\beta$. Increase the sample count or bond dimension if the fit limits accuracy.

The fit uses an identity-centered importance prior with full support at every step. Sampling only from $|\rho(s,t)|^2$ can miss newly generated entries, even after a warm start. For MPDOs with the transverse-field Ising Hamiltonian, all single-spin flip contributions are evaluated in one differentiated contraction instead of a separate contraction per flip. For an open MPDO and any other nearest-neighbour Hamiltonian on its chain, two contractions per sample give both sides of $H\rho + \rho H$. The default damped solve uses the smaller of parameter and sample space; use `ImaginaryTime(matrix_free=True)` if the dense Jacobian or Gram matrix will not fit, at the cost of more contractions. The matrix-free solve recomputes derivatives one batch at a time; `Resources(chunk_size_gradient=...)` controls the batch size (if unset, the matrix-free solve uses `chunk_size`, or 64).

## Examples

[Every ansatz family](examples/ansatz/README.md) on the 4 × 4 Ising model, through the experiment API; the [spin-SBS study](examples/spin_sbs/README.md) and its [notebook](examples/spin_sbs/SpinSBS.ipynb) benchmark backflow string-bond states with MinSR:

~~~sh
python -m examples.ansatz                   # ground states
python -m examples.ansatz --beta 0.4        # Rényi-2 states
python -m examples.spin_sbs --beta-r 0.4 --diagnostics
python -m examples.peps --L 6 --D 4         # PEPS: full contractions against reused environments
~~~

## Development

~~~sh
uvx pre-commit install      # ruff on every commit; a commit stops when the hooks fix files
ruff check . && ruff format --check .
python -m pytest -q
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=2 python -m pytest -q -n 4 --dist worksteal  # as in CI
~~~

The [workflow](.github/workflows/spin-vmc.yml) runs on Python 3.14 with two logical CPU devices. These checks cover JIT and sharding compatibility, not multi-host performance. Update the NetKet pin deliberately: review upstream breaking changes, rerun the CPU job, then compare fixed-seed VMC estimates and warmed timings before adopting a new revision.
