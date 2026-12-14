# Feedforward Tensor Network States Simulator

**Start with [the executed spin notebook](examples/spin_sbs/SpinSBS.ipynb).** Current NetKet/JAX migration: [Backflow SBS quickstart, tested scope and SR conventions](examples/spin_sbs/README.md). Python 3.14 or later. The historical examples are separate from the tested spin workflow.

## Scientific goal: finite-temperature backflow SBS

**At the same computational cost, does neural backflow improve a thermal string-bond state (SBS) over a bare SBS?** Our first target is the 2D transverse-field Ising model. Ground-state VMC provides a baseline; the main comparison is at finite temperature.

We purify the state as $\tilde\rho=\Psi\Psi^\dagger$ and normalize by its trace. The encoder reads the physical spin configuration only. This lets us sum over the auxiliary indices in each string contraction. Following [Lu, Giudice & Cirac](https://arxiv.org/abs/2401.14243v2), we minimize

$$
\mathcal F_R = \beta_R \operatorname{tr}(\rho H) + \ln\operatorname{tr}(\rho^2)
             = \beta_R E - S_2.
$$

The force uses diagonal and doubled samples. Effective stochastic reconfiguration pairs independent diagonal chains. A lower energy alone does not establish a lower thermal objective.

- [Ising study](https://github.com/LionSR/FeedforwardTNS/issues/13): compare bare, MLP and graph backflow at fixed $\beta_R$, reporting $\mathcal F_R$ per site with uncertainty and elapsed time. The [existing pilot](examples/spin_sbs/scaling/README.md) measured energy, not this comparison.
- [Square chiral spin liquid](https://github.com/LionSR/FeedforwardTNS/issues/20): extend the comparison after validating complex purification gradients and the complex SR metric. This thermal calculation is not yet a demonstrated result.

[Scientific roadmap](https://github.com/LionSR/FeedforwardTNS/issues/8) · [Methods and reproducible commands](examples/spin_sbs/README.md)

## Shared notation

Use the [FlowNGS notation and basis conventions](https://github.com/LionSR/FlowNGS/blob/dbd7dffecab216a71e19b4db5f8f4fbaa49275d1/NOTATION.md) at the boundary between the two independent libraries. Spinful occupation vectors are ordered down then up. A doubled replica $(s,s')$ is not the Nambu operator $C=(c,c^\dagger)^T$. For cross-benchmarks, `energy` is per physical site, `mx` per site and `zz` per bond. Report $S_2=-\ln\mathcal P$ and $\mathcal P=\operatorname{tr}\rho^2$ separately from von Neumann entropy $S$; a common numeric value of $\beta_R$ and $\beta$ does not imply the same state.

## Table of Contents

1. [Description](#description)
2. [Supported Models](#supported-models)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Example](#example)

<a name="description"></a>

## Description

This project is a simulator for feedforward tensor networks, which are used to model the equilibrium states of quantum many-body systems. We use the variational principle to simulate the ground state and thermal states of a given many-body Hamiltonian. For ground state simulations, we use variational Monte Carlo (VMC) to optimize the variational parameters so as to minimize the energy. For thermal state simulations, we minimize the Rényi free energy of a variational state.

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

~~~sh
python -m examples.spin_sbs                         # Ground state
python -m examples.spin_sbs --beta-r 0.4            # Rényi-2
python -m examples.spin_sbs --beta-r 0.4 --diagnostics
~~~

## Example

The [spin notebook](examples/spin_sbs/SpinSBS.ipynb) and [command-line study](examples/spin_sbs/README.md) use the same Ising driver factory. For legacy workflows, see main_pure.py and main_mixed.py; do not assume old spin-ordering checkpoints are compatible.

## Development

~~~sh
ruff check netketx tests examples/spin_sbs *.py
python -m pytest -q
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=2 python -m pytest -q
~~~

The [workflow](.github/workflows/spin-vmc.yml) runs on Python 3.14 with two logical CPU devices. These checks cover JIT and sharding compatibility, not multi-host performance. Update the NetKet pin deliberately: review upstream breaking changes, rerun the CPU job, then compare fixed-seed VMC estimates and warmed timings before adopting a new revision.
