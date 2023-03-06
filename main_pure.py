from args_parsers import get_parser_pure

parser = get_parser_pure()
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
    get_sampler_pure,
    get_model_pure,
    # get_pure_task_name,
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
task_name = "GS"

## Problem
N = args.N
problem = args.problem

ham, hi, lattice, ham_name = get_ham(args)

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
sa, sampler_name = get_sampler_pure(hi, lattice, args, ham=ham)
print("Sampler name: ", sampler_name)
print("Sampler: ", sa)

## Optimizer
print("\n\n## Optimizers:")
op, preconditioner, op_name = get_optimizer(args)
print("op_name: ", op_name)
print("Optimizer: ", op)
print("Preconditioner: ", preconditioner)

## Model
print("\n\n## Models:")
ma, ma_name = get_model_pure(hi, args)
print("ma_name: ", ma_name)
print("Model: ", ma)

## Variational state model
print("\n\n## Variational State:")

if args.cpu:
    n_discard_per_chain = args.n_samples // 10
else:
    n_discard_per_chain = 20

vs = nk.vqs.MCState(
    sampler=sa,
    model=ma,
    n_samples=args.n_samples,
    n_discard_per_chain=n_discard_per_chain,
)

print("Vqs:\n", vs)

print("\n\n## Before the optimization")

print("\n### Time it")
for i in range(2):
    start = time.time()
    energy = vs.expect(ham)
    end = time.time()
    print(f"vs.expect(ham) took {end - start} seconds")

print("\n### Initial expectation values")
print(f"energy={energy}")

## Driver
print("\n\n## VMC Driver:")

gs = nk.VMC(
    hamiltonian=ham,
    sampler=sa,
    optimizer=op,
    variational_state=vs,
    preconditioner=preconditioner,
)
print("gs: ", gs)


# filename

DirName = f"{ham_name}"

filename = f"Ham{ham_name}_Mode{task_name}_Model{ma_name}_Sampler{sampler_name}_Optimizer{op_name}"
print(f"\n\n## The filename is {filename}")
# fullfilename = f"{DirName}/Data/{filename}"
fullfilename = f"Data/{filename}"
ensure_dir(fullfilename)

print("\n\n## Optimization started\n")
start = time.time()

gs.run(
    args.n_iters,
    out=fullfilename,
    obs=obs,
    callback=nkx.callbacks.MonitorAcceptanceRatioPure,
    # callback=nk.callbacks.InvalidLossStopping(patience=10),
)
end = time.time()

print("The optimization took", end - start, "seconds")


print("\n## After the optimization")

print("\n### Final expectation values")
energy = vs.expect(ham)
print(f"energy={energy}")
