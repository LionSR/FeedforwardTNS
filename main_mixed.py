import os, json, time
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np
import math

from jax import numpy as jnp
import netket as nk
import netketx as nkx
import flax

from get_utils import get_obs, get_ham, get_sampler, get_optimizer, get_variational_state, get_filename

print(f"mpi.n_nodes={nk.utils.mpi.n_nodes}, mpi.rank={nk.utils.mpi.rank}\n",)

## Parameters
import argparse

## Parser
from args_parser_mixed import get_parser
parser = get_parser()
args = parser.parse_args()
print(args)
args.n_chains_per_rank = args.n_chains // nk.utils.mpi.n_nodes

### Hamiltonian 
problem = args.problem
N = args.N
total_sz = args.totalsz
pbc = args.pbc
sign_rule = args.signrule

### Variational state: EPDO
width = args.width
strides = args.strides
dilation = args.dilation
kraus_dim = args.kraus_dim
sym = args.sym

### Sampler
n_samples = args.n_samples
n_samples_diag = args.n_samples_diag
n_chains = args.n_chains
n_chains_per_rank = n_chains // nk.utils.mpi.n_nodes

customSampler = args.custom
hamiltonianSampler = args.hamiltonian
hamiltonianDiagSampler = args.hamiltoniandiag
exchangeSampler = args.exchange
exactSampler = args.exact
twolocaldiagSampler = args.twolocaldiag

### Optimizer
lr = args.lr
n_iters = args.n_iters
preconditioner = args.sr
sgd = args.sgd
diag_shift = args.diag_shift

if args.entropy_mode:
    print("entropy mode")
    task = "entropy"
    monitor_finite_energy = False
    monitor_free_energy = False
    monitor_entropy = True
elif args.beta_mode:
    print("beta mode")
    task = "BETA"
    
    # monitor_entropy = args.monitor_entropy
    # monitor_free_energy = True
    monitor_free_energy = args.monitor_free_energy
    monitor_finite_energy = False
    monitor_entropy = False

    if args.hundredbeta > 0:
        invT = args.hundredbeta / 100.0
    else:
        invT = args.tenbeta / 10.0
    multiplier = invT
    
elif args.lamda_mode:
    print("lamda mode")
    task = "LAMDA"
    lamda = args.lamda
    multiplier = lamda
    monitor_finite_energy = True
    monitor_free_energy = False
    monitor_entropy = False
    
    monitor_finite_energy = args.monitor_finite_energy
    if args.ten_energy_density >= 0:
        E_density = -args.ten_energy_density / 10.0
        E = -args.ten_energy_density / 10.0 * N
    else:
        E_density = -args.energy / N
        E = -args.energy

elif args.energy_mode:
    print("energy mode")
    task = "energy"
    monitor_finite_energy = False
    monitor_free_energy = False
    monitor_entropy = False


### Problem
ham, hi, lattice = get_ham(problem, N, args)
hi_hi = nk.hilbert.DoubledHilbert(hi)
print(ham)

if N <= 20:
    evals = nk.exact.lanczos_ed(ham, k=2, compute_eigenvectors=False)
    print("eigenvalues with netket:", evals)
    exact_gs_energy = evals[0]
    print(f"The exact ground-state energy/density are E0={exact_gs_energy} and E0/N={exact_gs_energy/N}")

### Observables
obs = get_obs(problem, hi, lattice)
print(obs)

### Sampler
sa, sa_diag = get_sampler(args)

### Optimizer

op, preconditioner = get_optimizer(args)


### Variational state: EPDO

filename = get_filename(args)

