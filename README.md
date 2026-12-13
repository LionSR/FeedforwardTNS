# Feedforward Tensor Network States Simulator

**Start with [the executed spin notebook](examples/spin_sbs/SpinSBS.ipynb).** Current NetKet/JAX migration: [Backflow SBS quickstart, tested scope and SR conventions](examples/spin_sbs/README.md). The sections below document the legacy examples.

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

To install the required dependencies, run the following command:

```python
pip install -e .
```

<a name="usage"></a>

## Usage

To run the simulator, execute the following commands:

```python
python main_pure.py

python main_mixed.py
```

<a name="example"></a>

## Example

An example of a simple feedforward tensor network can be found in the 'examples' folder. To run the example, execute the following command:

```python
python examples/simple_network.py
```

The codebase is organized into several modules and submodules, each containing related functions and classes. For example, the netketx.models module contains classes for different types of tensor network models. The codebase also includes various utility functions and classes for handling operations such as initialization, gradient computation, and entropy calculation. It also includes a driver for the Variational Monte Carlo method.
