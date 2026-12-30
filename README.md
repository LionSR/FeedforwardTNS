# Feedforward Tensor Network States Simulator

Variational ground and thermal states with feedforward tensor networks on NetKet. Python 3.14 or later. Start with [Usage](#usage).

## Scientific goal: finite-temperature backflow SBS

**At the same computational cost, does neural backflow improve a thermal string-bond state (SBS) over a bare SBS?** The targets are, in order, the 2D transverse-field Ising model, the 2D Heisenberg model and the square chiral spin liquid. Ground-state VMC provides a baseline; the main comparison is at finite temperature.

We purify the state as $\tilde\rho=\Psi\Psi^\dagger$ and normalize by its trace. The encoder reads the physical spin configuration only. This lets us sum over the auxiliary indices in each string contraction. Following [Lu, Giudice & Cirac](https://arxiv.org/abs/2401.14243v2), we minimize

$$
\mathcal F_R = \beta_R \mathrm{tr}(\rho H) + \ln\mathrm{tr}(\rho^2)
             = \beta_R E - S_2.
$$

The force uses diagonal and doubled samples. Effective stochastic reconfiguration pairs independent diagonal chains. A lower energy alone does not establish a lower thermal objective.

- [Ising study](https://github.com/LionSR/FeedforwardTNS/issues/13): compare bare, MLP and graph backflow at fixed $\beta_R$, reporting $\mathcal F_R$ per site with uncertainty and elapsed time. A [first comparison](examples/spin_sbs/README.md) on 3 × 3 and 4 × 4 sites with three random starts finds a lower $\mathcal F_R$ with backflow at the same number of updates. Larger lattices, other temperatures and a comparison at the same run time are open.
- Heisenberg model: repeat the comparison with the `Heisenberg` problem and the `BackflowSBDO` ansatz of the [experiment layer](#usage). No result is reported here yet.
- [Square chiral spin liquid](https://github.com/LionSR/FeedforwardTNS/issues/20): extend the comparison after validating complex purification gradients and the complex SR metric. This thermal calculation is not yet a demonstrated result.

[Scientific roadmap](https://github.com/LionSR/FeedforwardTNS/issues/8) · [Methods and commands](examples/spin_sbs/README.md)

## Shared notation

In comparisons with [gaussianx](https://github.com/LionSR/gaussianx), the library for Gaussian states, its [notation and basis conventions](https://github.com/LionSR/gaussianx/blob/main/NOTATION.md) hold. Spinful occupation vectors are ordered down then up. A doubled replica $(s,s')$ is not the Nambu operator $C=(c,c^\dagger)^T$. For cross-benchmarks, `energy` is per physical site, `mx` per site and `zz` per bond. Report $S_2=-\ln\mathcal P$ and $\mathcal P=\mathrm{tr}\rho^2$ separately from von Neumann entropy $S$; a common numeric value of $\beta_R$ and $\beta$ does not imply the same state.

## Models

The names below are those of the [experiment layer](netketx/experiment/ansatz.py). The Flax modules behind them are in `netketx.models` and also work in variational states that you build yourself.

| Family | Pure state | Density operator |
|---|---|---|
| Matrix product states, also with diagonal matrices | `MPS`, `DiagMPS` | `MPDO`, `DiagMPDO` |
| String-bond states: products of matrix product chains along snakes | `SnakeSBS` | `SnakeSBDO` |
| The same along all rows and columns of a square lattice, with two ways to store the tensors | `LinesSBS`, `LiftedSBS` | `LinesSBDO`, `LiftedSBDO` |
| The same with diagonal matrices | `DiagSBS` | `DiagSBDO` |
| String-bond states with neural backflow | `BackflowSBS` | `BackflowSBDO` |
| Projected entangled pair states on an open square lattice | `PEPS` | `PEPDO` |
| Entangled plaquette states with one layer, and deep feedforward networks of plaquette tensors | `EPS`, `DeepEPS` | `EPDO`, `DeepEPDO` |
| Neural networks, and products of a network with plaquettes | `RBM`, `Jastrow`, `EPSxRBM` | `NDM`, `EPDOxNDM` |

The string-bond states of snakes, rows and columns, those with backflow, the projected entangled pair states and the deep networks need a square lattice. The other families also describe chains.

Ground states are found by variational Monte Carlo. For thermal states, projected imaginary-time evolution prepares a Gibbs state. Minimizing the Rényi-2 free energy at $\beta_R$ gives the Rényi-2 ensemble, which is in general not a Gibbs state.

## Installation

Use Python 3.14 and the pinned NetKet development commit in [pyproject.toml](pyproject.toml). The pin tracks the 3.24 development line, not a released 3.24 wheel.

~~~sh
uv venv --python 3.14
source .venv/bin/activate
uv pip install -e '.[test,notebook]'
uv pip check
~~~

On a GPU the first training step can take a minute or more, almost all of it compilation. The [compilation cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html) of JAX keeps the compiled programs for later runs with the same model, sizes, JAX version and kind of device:

~~~sh
export JAX_COMPILATION_CACHE_DIR=~/.cache/jax  # a directory that only you can write to
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0  # also keep the many small programs
~~~

For 8 × 8 sites, `bond_dim=4`, 4096 samples and `rule="strings"` on one GPU, this shortened the first step of a repeated run from 61 to 9 seconds for `LinesSBDO` and from 101 to 17 seconds for `SnakeSBDO`.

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

[Every ansatz family](examples/ansatz/README.md) on the 4 × 4 Ising model, and [string-bond states with and without backflow](examples/spin_sbs/README.md) for ground states and thermal states, with a [notebook](examples/spin_sbs/SpinSBS.ipynb). Both compare with the exact result:

~~~sh
python -m examples.ansatz                   # ground states
python -m examples.ansatz --beta 0.4        # Rényi-2 states
python -m examples.spin_sbs                 # string-bond states with and without backflow
python -m examples.peps --L 6 --D 4         # PEPS: full contractions against reused environments
~~~

## Development

[AGENTS.md](AGENTS.md) says where code belongs, which conventions and numerical rules hold, and how to run the checks.
