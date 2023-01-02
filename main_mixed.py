import os, json, time
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np
import math

from jax import numpy as jnp
import netket as nk
import netketx as nkx
import flax

print(f"mpi.n_nodes={nk.utils.mpi.n_nodes}, mpi.rank={nk.utils.mpi.rank}\n\n",)

from get_utils import get_obs, get_ham, get_optimizer
from get_utils import get_sampler_mixed
from get_utils import get_model_mixed
# from get_utils improt get_variational_state_mixed


## Parser
from args_parsers import get_parser_mixed
parser = get_parser_mixed()
args = parser.parse_args()
print("## Arguments:\n", args, "\n\n")
args.n_chains_per_rank = args.n_chains // nk.utils.mpi.n_nodes
if args.dtype in ["complex64", np.complex64]:
    args.dtype = np.complex64
elif args.dtype in ["complex128", np.complex128]:
    args.dtype = np.complex128


## Mode
if args.entropy_mode:
    print("## Mode: entropy maximization")
    task = "ENTROPY"
    monitor_finite_energy = False
    monitor_free_energy = False
    monitor_entropy = True
elif args.beta_mode:
    print("## Mode: FreeEnergy(Beta) minimization")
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
    print("## Mode: FreeEnergy(LAMDA) minimization")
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
    print("## Mode: Energy minimization")
    task = "ENERGY"
    monitor_finite_energy = False
    monitor_free_energy = False
    monitor_entropy = False


## Problem
N = args.N
problem = args.problem

ham, hi, lattice = get_ham(args)
hi_hi = nk.hilbert.DoubledHilbert(hi)

print("## Problem: ", problem)
print("### Hamiltonian: ",ham)
if N <= 20:
    evals = nk.exact.lanczos_ed(ham, k=2, compute_eigenvectors=False)
    print("Eigenvalues with lanczos:", evals)
    exact_gs_energy = evals[0]
    print(f"The exact ground-state energy/density are E0={exact_gs_energy} and E0/N={exact_gs_energy/N}")
print("Hilbert space: ", hi)


## Observables
print("\n\n### Observables:")
obs = get_obs(problem, hi, lattice)
print(obs.keys())

## Sampler
print("\n\n## Samplers:")
sa, sa_diag = get_sampler_mixed(hi, hi_hi, lattice, args, ham=ham)
print("Offdiagonal sampler: ", sa)
print("Diagonal sampler: ", sa_diag)

## Optimizer
print("\n\n## Optimizers:")
op, preconditioner = get_optimizer(args)
print("Optimizer: ", op)
print("Preconditioner: ", preconditioner)


## Model
print("\n\n## Models:")
ma = get_model_mixed(hi, args)
print("Model: ", ma)


## Variational state model
print("\n\n## Variational State:")
vs = nkx.vqs.MCMixedState(
    sampler=sa, model=ma, sampler_diag=sa_diag, n_samples=args.n_samples, n_samples_diag=args.n_samples_diag, 
)
print("Offdiagonal vqs:\n", vs)
print("Diagonal vqs:\n", vs.diagonal)


## Driver
print("\n\n## VMC Driver:")
n_iters = args.n_iters

# filename = get_filename(args)

log = nk.logging.RuntimeLog()
gs = nkx.VMC_Renyi(ham, op, beta=multiplier, variational_state=vs,
               free_energy_mode = True, monitor_free_energy=True, preconditioner=preconditioner)

# if args.energy_mode:
    

print("\n\n## Before the optimization")

print("\n### Time it")
for i in range(2):
    start = time.time()
    energy = vs.expect(ham)
    end = time.time()
    print(f"vs.expect(ham) took {end - start} seconds")

    start = time.time()
    entropy, purity = vs.entropy_sample()
    end = time.time()
    print(f"vs.entropy_sample() took {end - start} seconds")

    start = time.time()
    _, grad_ham = vs.expect_and_grad_operator(ham)
    end = time.time()
    print("vs.expect_and_grad_operator(ham) took", end - start, "seconds")

    start = time.time()
    grad_entropy = vs.entropy_grad()
    end = time.time()
    print("vs.entropy_grad() took", end - start, "seconds")

    if args.beta_mode:
        start = time.time()
        _, grad_free_energy = vs.free_energy_and_grad(ham, multiplier)
        end = time.time()
        print("vs.free_energy_and_grad(ham, multiplier) took", end - start, "seconds")
    elif args.lamda_mode:
        start = time.time()
        _, grad_finite_energy = vs.finite_energy_and_grad(ham, multiplier, E)
        end = time.time()
        print("vs.finite_energy_and_grad(ham, multiplier, E) took", end - start, "seconds")
    print("\n")

print("\n### Expectation values")
print(f"energy={energy}")
print(f"entropy={entropy}, purity={purity}")
if args.beta_mode:
    free_energy = multiplier*energy.mean - entropy.mean
    print("FreeEnergy(Beta): ", free_energy)
elif args.lamda_mode:
    free_energy = -entropy.mean + (multiplier**2)*(args.E-energy.mean)**2/2
    print("FreeEnergy(Lamda): ", free_energy)



print("\n\n## Optimization started\n")
start = time.time()
gs.run(n_iters, out=log, obs=obs)
end = time.time()

print("The optimization took", end - start, "seconds")

print("\n## After the optimization")

print("\n### Expectation values")
energy = vs.expect(ham)
entropy, purity = vs.entropy_sample()

print(f"energy={energy}")
print(f"entropy={entropy}, purity={purity}")
if args.beta_mode:
    free_energy = multiplier*energy.mean - entropy.mean
    print("FreeEnergy(Beta): ", free_energy)
elif args.lamda_mode:
    free_energy = -entropy.mean + (multiplier**2)*(args.E-energy.mean)**2/2
    print("FreeEnergy(Lamda): ", free_energy)