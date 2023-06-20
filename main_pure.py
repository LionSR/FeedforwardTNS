## Parser
from args_parsers import get_parser_pure

parser = get_parser_pure()
args = parser.parse_args()
print("## Arguments:\n", args, "\n\n")

import os

if args.cpu:
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
else:
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{rank}"
    print(f"Using GPU (rank {rank})")

import jax

key = jax.random.PRNGKey(0)

import netket as nk
import netketx as nkx

import time
import numpy as np
from jax import numpy as jnp
import flax

from mpi4py import MPI

from get_utils import (
    get_obs,
    get_ham,
    get_optimizer,
    get_sampler_pure,
    get_model_pure,
)
from netketx.utils import report_time, ensure_dir, load_latest_variational_state

print(f"mpi.n_nodes={nk.utils.mpi.n_nodes}, mpi.rank={nk.utils.mpi.rank}\n\n")
# print(f"{rank} -> {jax.devices()}")

## Parser
args.n_chains_per_rank = args.n_chains // nk.utils.mpi.n_nodes
dtype_mapping = {
    "complex64": jnp.complex64,
    "complex128": jnp.complex128,
    "float64": jnp.float64,
    "float32": jnp.float32,
    "float": jnp.float64,
    "complex": jnp.complex128,
}
args.dtype = dtype_mapping.get(args.dtype, args.dtype)

N = args.N

## Mode
task_name = "GS"

## Problem
N = args.N
problem = args.problem

ham, hi, lattice, ham_name = get_ham(args)

print(f"## Problem: {problem}")
print(f"### Hamiltonian: {ham_name}")
print(ham)
if N <= 20:
    evals = nk.exact.lanczos_ed(ham, k=2, compute_eigenvectors=False)
    print(f"Eigenvalues with lanczos: {evals}")
    exact_gs_energy = evals[0]
    print(f"The exact ground-state energy/density are E0={exact_gs_energy} and E0/N={exact_gs_energy/N}")
print(f"Hilbert space: {hi}")

## Observables
print("\n\n### Observables:")
obs = get_obs(problem, ham, hi, lattice, args.obs_fast)
print(obs.keys())

## Sampler
print("\n\n## Samplers:")
sa, sampler_name = get_sampler_pure(hi, lattice, args, ham=ham)
print(f"Sampler name: {sampler_name}")
print(f"Sampler: {sa}")

## Optimizer
print("\n\n## Optimizers:")
op, preconditioner, op_name = get_optimizer(args)
print(f"op_name: {op_name}")
print(f"Optimizer: {op}")
print(f"Preconditioner: {preconditioner}")

## Model
print("\n\n## Models:")
ma, ma_name = get_model_pure(hi, args)
print(f"ma_name: {ma_name}")
print(f"Model: {ma}")

## Variational state model
print("\n\n## Variational State:")

# make n_discard_per_chain and n_discard_per_chain_diag dependent on the number of samples/chains are not good ideas.
# Maybe it should be a fixed number, such as 10.
# This makes sampling a lot faster when sampling is the bottleneck.

n_discard_per_chain = 10 if args.cpu else 2
# n_discard_per_chain = args.n_samples // 10 if args.cpu else 2

if args.real:
    vs = nkx.vqs.MCStateReal(
        sampler=sa,
        model=ma,
        n_samples=args.n_samples,
        n_discard_per_chain=n_discard_per_chain,
        chunk_size=args.chunk_size,
    )
else:
    vs = nk.vqs.MCState(
        sampler=sa,
        model=ma,
        n_samples=args.n_samples,
        n_discard_per_chain=n_discard_per_chain,
        chunk_size=args.chunk_size,
    )


print("Vqs:\n", vs)

# filename
filename = f"Ham{ham_name}_Mode{task_name}_Model{ma_name}_Sampler{sampler_name}_Optimizer{op_name}"
print(f"\n\n## The filename is {filename}")

# try to load from previous runs
if args.continue_niters > 0:
    total_continued_niters, vs = nkx.utils.load_latest_variational_state("Data", filename, vs)
    filename = f"{filename}_Continued{total_continued_niters + args.continue_niters}"
    print(f"Continued for {total_continued_niters} iterations.\n Continue for {args.continue_niters} iterations.\n The filename is {filename}")

    args.niters = args.continue_niters
    if args.decrease_lr:
        args.lr = args.lr * 0.1
        print(f"Decrease learning rate to {args.lr}.")

    op, preconditioner, op_name = get_optimizer(args)
    print(f"New op_name: {op_name}")
    print(f"New Optimizer: {op}")
    print(f"New Preconditioner: {preconditioner}")

fullfilename = f"Data/{filename}"
nkx.utils.ensure_dir(fullfilename)


if args.filename_loadfrom is not None:
    with open(f"{args.filename_loadfrom}.mpack", "rb") as file:
        vs.variables = flax.serialization.from_bytes(vs.variables, file.read())
        print(f"Loading from file: {args.filename_loadfrom}")


print("\n\n## Before the optimization")

print("\n### Time it")
for i in range(2):
    with report_time("vs.sample()"):
        vs.sample()
        vs.samples.block_until_ready()
    with report_time("vs.expect(ham)"):
        energy = vs.expect(ham)
    with report_time("vs.expect_and_grad(ham)"):
        _, F = vs.expect_and_grad(ham)
        # might not be correct

print("\n### Initial expectation values")
print(f"Energy={energy}")


## Driver
print("\n\n## VMC Driver:")

gs = nk.VMC(
    hamiltonian=ham,
    sampler=sa,
    optimizer=op,
    variational_state=vs,
    preconditioner=preconditioner,
)
print(f"gs: {gs}")

print("\n\n## Optimization started\n")
start = time.time()

niters = args.niters
if args.continue_niters > 0:
    niters = args.continue_niters

gs.run(
    niters,
    out=fullfilename,
    obs=obs,
    callback=nkx.callbacks.MonitorAcceptanceRatioPure,
)
end = time.time()

print("The optimization took", end - start, "seconds")

print("\n## After the optimization")

print("\n### Final expectation values")
energy = vs.expect(ham)
print(f"Energy={energy}")
