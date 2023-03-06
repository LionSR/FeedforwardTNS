## Parser
from args_parsers import get_parser_mixed

parser = get_parser_mixed()
args = parser.parse_args()
print("## Arguments:\n", args, "\n\n")


import os, time

if args.cpu:
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
else:
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{rank}"
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    print("Using GPU")

import numpy as np
import math

from jax import numpy as jnp
import netket as nk
import netketx as nkx
import flax

print(f"mpi.n_nodes={nk.utils.mpi.n_nodes}, mpi.rank={nk.utils.mpi.rank}\n\n")
# print(f"{rank} -> {jax.devices()}")

from get_utils import (
    get_obs,
    get_ham,
    get_optimizer,
    get_sampler_mixed,
    get_model_mixed,
    get_mixed_task_name,
    ensure_dir,
)


## Parser
args.n_chains_per_rank = args.n_chains // nk.utils.mpi.n_nodes
if args.dtype in ["complex64", np.complex64]:
    args.dtype = np.complex64
elif args.dtype in ["complex128", np.complex128]:
    args.dtype = np.complex128
elif args.dtype in ["float64", np.float64]:
    args.dtype = np.float64
elif args.dtype in ["float32", np.float32]:
    args.dtype = np.float32

N = args.N

## Mode
args, task_name = get_mixed_task_name(args)

## Problem
N = args.N
problem = args.problem

ham, hi, lattice, ham_name = get_ham(args)
hi_hi = nk.hilbert.DoubledHilbert(hi)

print("## Problem: ", problem)
print("### Hamiltonian: ", ham_name)
print(ham)
if N <= 20:
    evals = nk.exact.lanczos_ed(ham, k=2, compute_eigenvectors=False)
    print("Eigenvalues with lanczos:", evals)
    exact_gs_energy = evals[0]
    print(
        f"The exact ground-state energy/density are E0={exact_gs_energy} and E0/N={exact_gs_energy/N}"
    )
print("Hilbert space: ", hi)


## Observables
print("\n\n### Observables:")
obs = get_obs(problem, ham, hi, lattice)
print(obs.keys())

## Sampler
print("\n\n## Samplers:")
sa, sa_diag, sampler_name = get_sampler_mixed(hi, hi_hi, lattice, args, ham=ham)
print("Sampler name: ", sampler_name)
print("Offdiagonal sampler: ", sa)
print("Diagonal sampler: ", sa_diag)

## Optimizer
print("\n\n## Optimizers:")
op, preconditioner, op_name = get_optimizer(args)
print("op_name: ", op_name)
print("Optimizer: ", op)
print("Preconditioner: ", preconditioner)


## Model
print("\n\n## Models:")
ma, ma_name = get_model_mixed(hi, args)
print("ma_name: ", ma_name)
print("Model: ", ma)


## Variational state model
print("\n\n## Variational State:")

if args.cpu:
    n_discard_per_chain = args.n_samples // 10
    n_discard_per_chain_diag = args.n_samples_diag // 10
else:
    n_discard_per_chain = 20
    n_discard_per_chain_diag = 20

vs = nkx.vqs.MCMixedState(
    sampler=sa,
    model=ma,
    sampler_diag=sa_diag,
    n_samples=args.n_samples,
    n_samples_diag=args.n_samples_diag,
    n_discard_per_chain=n_discard_per_chain,
    n_discard_per_chain_diag=n_discard_per_chain_diag,
)
print("Offdiagonal vqs:\n", vs)
print("Diagonal vqs:\n", vs.diagonal)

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
        _, grad_free_energy = vs.free_energy_and_grad(ham, args.multiplier)
        end = time.time()
        print(
            "vs.free_energy_and_grad(ham, args.multiplier) took", end - start, "seconds"
        )
    elif args.lamda_mode:
        start = time.time()
        _, grad_finite_energy = vs.finite_energy_and_grad(ham, args.multiplier, args.E)
        end = time.time()
        print(
            "vs.finite_energy_and_grad(ham, args.multiplier, args.E) took",
            end - start,
            "seconds",
        )
    print("\n")

print("\n### Initial expectation values")
print(f"energy={energy}")
print(f"entropy={entropy}, purity={purity}")
if args.beta_mode:
    free_energy = args.multiplier * energy.mean - entropy.mean
    print("FreeEnergy(Beta): ", free_energy)
elif args.lamda_mode:
    free_energy = (
        -entropy.mean + (args.multiplier**2) * (args.E - energy.mean) ** 2 / 2
    )
    print("FreeEnergy(Lamda): ", free_energy)


## Driver
print("\n\n## VMC Driver:")

gs = nkx.VMC_Renyi(
    hamiltonian=ham,
    optimizer=op,
    multiplier=args.multiplier,
    energy_mode=args.energy_mode,
    entropy_mode=args.entropy_mode,
    beta_mode=args.beta_mode,
    lamda_mode=args.lamda_mode,
    monitor_entropy=args.monitor_entropy,
    monitor_free_energy=args.monitor_free_energy,
    monitor_finite_energy=args.monitor_finite_energy,
    variational_state=vs,
    preconditioner=preconditioner,
)
print("gs: ", gs)


# filename

# filename = get_filename_mixed(args)
DirName = f"{ham_name}"
filename = f"Ham{ham_name}_Mode{task_name}_Model{ma_name}_Sampler{sampler_name}_Optimizer{op_name}"
print(f"\n\n## The filename is {filename}")
# fullfilename = f"{DirName}/Data/{filename}"
fullfilename = f"Data/{filename}"
ensure_dir(fullfilename)

print("\n\n## Optimization started\n")
start = time.time()

# log = nk.logging.RuntimeLog()
# gs.run(n_iters, out=log, obs=obs)

gs.run(
    args.n_iters,
    out=fullfilename,
    obs=obs,
    callback=nkx.callbacks.MonitorAcceptanceRatioMixed,
    # callback=nk.callbacks.InvalidLossStopping(patience=10),
)
end = time.time()

print("The optimization took", end - start, "seconds")

print("\n## After the optimization")

print("\n### Final expectation values")
energy = vs.expect(ham)
entropy, purity = vs.entropy_sample()

print(f"energy={energy}")
print(f"entropy={entropy}, purity={purity}")
if args.beta_mode:
    free_energy = args.multiplier * energy.mean - entropy.mean
    print("FreeEnergy(Beta): ", free_energy)
elif args.lamda_mode:
    free_energy = (
        -entropy.mean + (args.multiplier**2) * (args.E - energy.mean) ** 2 / 2
    )
    print("FreeEnergy(Lamda): ", free_energy)
