## Parser
from args_parsers import get_parser_mixed

parser = get_parser_mixed()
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
    print("Using GPU")

import jax

key = jax.random.PRNGKey(0)

import netket as nk
import netketx as nkx

import time
import numpy as np
from jax import numpy as jnp
import flax

from get_utils import (
    get_obs,
    get_ham,
    get_optimizer,
    get_sampler_mixed,
    get_model_mixed,
    get_mixed_task_name,
)
from netketx.utils import report_time


print(f"mpi.n_nodes={nk.utils.mpi.n_nodes}, mpi.rank={nk.utils.mpi.rank}\n\n")
# print(f"{rank} -> {jax.devices()}")


## Parser
args.n_chains_per_rank = args.n_chains
if args.n_chains_diag == 0:
    args.n_chains_per_rank_diag = args.n_chains_per_rank
else:
    args.n_chains_per_rank_diag = args.n_chains_diag

dtype_mapping = {
    "complex64": jnp.complex64,
    "complex128": jnp.complex128,
    "float64": jnp.float64,
    "float32": jnp.float32,
}
args.dtype = dtype_mapping.get(args.dtype, args.dtype)


N = args.N

## Mode
args, task_name, task_name_previous = get_mixed_task_name(args)

## Problem
N = args.N
problem = args.problem

ham, hi, lattice, ham_name = get_ham(args)
hi_hi = nk.hilbert.DoubledHilbert(hi)

print(f"## Problem: {problem}")
print(f"### Hamiltonian: {ham_name}")
print(ham)
if N <= 20:
    evals = nk.exact.lanczos_ed(ham, k=2, compute_eigenvectors=False)
    print("Eigenvalues with lanczos:", evals)
    exact_gs_energy = evals[0]
    print(f"The exact ground-state energy/density are E0={exact_gs_energy} and E0/N={exact_gs_energy/N}")
print(f"Hilbert space: {hi}")


## Observables
print("\n\n### Observables:")
obs = get_obs(problem, ham, hi, lattice, args.obs_fast)
print(obs.keys())

## Sampler
print("\n\n## Samplers:")
sa, sa_diag, sampler_name = get_sampler_mixed(hi, hi_hi, lattice, args, ham=ham)
print("Sampler name: ", sampler_name)
print(f"Offdiagonal sampler: {sa}")
print(f"Diagonal sampler: {sa_diag}")

## Optimizer
print("\n\n## Optimizers:")
op, preconditioner, op_name = get_optimizer(args)
print(f"op_name: {op_name}")
print(f"Optimizer: {op}")
print(f"Preconditioner: {preconditioner}")


## Model
print("\n\n## Models:")
ma, ma_name = get_model_mixed(hi, args)
print(f"ma_name: {ma_name}")
print(f"Model: {ma}")


## Variational state model
print("\n\n## Variational State:")

# make n_discard_per_chain and n_discard_per_chain_diag dependent on the number of samples/chains are not good ideas.
# Maybe it should be a fixed number, such as 10.
# This makes sampling a lot faster when sampling is the bottleneck.

n_discard_per_chain = 50 if args.cpu else 5
n_discard_per_chain_diag = 50 if args.cpu else 5

# n_discard_per_chain = args.n_samples // 10 if args.cpu else 4
# n_discard_per_chain_diag = args.n_samples_diag // 10 if args.cpu else 2

if args.real:
    print("Using real vqs")
    vs = nkx.vqs.MCMixedStateReal(
        sampler=sa,
        model=ma,
        sampler_diag=sa_diag,
        n_samples=args.n_samples,
        n_samples_diag=args.n_samples_diag,
        n_discard_per_chain=n_discard_per_chain,
        n_discard_per_chain_diag=n_discard_per_chain_diag,
        chunk_size=args.chunk_size,
    )
else:
    vs = nkx.vqs.MCMixedState(
        sampler=sa,
        model=ma,
        sampler_diag=sa_diag,
        n_samples=args.n_samples,
        n_samples_diag=args.n_samples_diag,
        n_discard_per_chain=n_discard_per_chain,
        n_discard_per_chain_diag=n_discard_per_chain_diag,
        chunk_size=args.chunk_size,
    )
print("Offdiagonal vqs:\n", vs)
print("Diagonal vqs:\n", vs.diagonal)

if args.start_from_identity:
    print("Starting from identity variational state")
    params_iden = nkx.utils.identity_initializer(args, vs.parameters)
    vs.parameters = params_iden

# filename
filename = f"Ham{ham_name}_Mode{task_name}_Model{ma_name}_Sampler{sampler_name}_Optimizer{op_name}"
print(f"\n\n## The filename is {filename}")

# try to load from previous with a slightly different betas
if task_name_previous != task_name:
    filename_previous = f"Ham{ham_name}_Mode{task_name_previous}_Model{ma_name}_Sampler{sampler_name}_Optimizer{op_name}"
    total_continued_niters, vs = nkx.utils.load_latest_variational_state("Data", filename_previous, vs)
    print(f"Continued for {total_continued_niters} iterations.\n The previous filename is {filename_previous}")


# try to load from previous runs with the same beta
if args.continue_niters > 0:
    total_continued_niters, vs = nkx.utils.load_latest_variational_state("Data", filename, vs)
    filename = f"{filename}_Continued{total_continued_niters + args.continue_niters}"
    print(f"Continued for {total_continued_niters} iterations.\n Continue for {args.continue_niters} iterations.\n The filename is {filename}")

    args.niters = args.continue_niters
    if args.decrease_lr:
        args.lr = args.lr * 0.3
        args.diag_shift = args.diag_shift * 0.3
        print(f"Decrease learning rate to {args.lr}, diag_shift decreased to {args.diag_shift}")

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
    with report_time("vs.sample_diag()"):
        vs.diagonal.sample()
        vs.diagonal.samples.block_until_ready()
    with report_time("vs.expect(ham)"):
        energy = vs.expect(ham)
    if args.monitor_entropy or args.monitor_free_energy or args.monitor_finite_energy:
        with report_time("vs.entropy_sample()"):
            entropy, purity = vs.entropy_sample()
    with report_time("vs.expect_and_grad_operator(ham)"):
        _, grad_ham = vs.expect_and_grad_operator(ham)
    with report_time("vs.entropy_grad()"):
        grad_entropy = vs.entropy_grad()

    if args.beta_mode:
        with report_time("vs.free_energy_and_grad(ham, args.multiplier)"):
            _, grad_free_energy = vs.free_energy_and_grad(ham, args.multiplier)
    elif args.lamda_mode:
        with report_time("vs.finite_energy_and_grad(ham, args.multiplier, args.E)"):
            _, grad_finite_energy = vs.finite_energy_and_grad(ham, args.multiplier, args.E)
    print("\n")

print("\n### Initial expectation values")
print(f"energy={energy}")
if args.monitor_entropy or args.monitor_free_energy or args.monitor_finite_energy:
    print(f"entropy={entropy}, purity={purity}")
    if args.beta_mode:
        free_energy = args.multiplier * energy.mean - entropy.mean
        print(f"FreeEnergy(Beta): {free_energy}")
    elif args.lamda_mode:
        free_energy = -entropy.mean + (args.multiplier**2) * (args.E - energy.mean) ** 2 / 2
        print(f"FreeEnergy(Lamda): {free_energy}")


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
print(f"gs: {gs}")

print("\n\n## Optimization started\n")

niters = args.niters
if args.continue_niters > 0:
    niters = args.continue_niters

start = time.time()
gs.run(
    niters,
    out=fullfilename,
    obs=obs,
    callback=nkx.callbacks.MonitorAcceptanceRatioMixed,
)
end = time.time()

print("The optimization took", end - start, "seconds")

print("\n## After the optimization")

print("\n### Final expectation values")
energy = vs.expect(ham)
print(f"energy={energy}")
if args.monitor_entropy or args.monitor_free_energy or args.monitor_finite_energy:
    entropy, purity = vs.entropy_sample()
    print(f"entropy={entropy}, purity={purity}")

    if args.beta_mode and args.monitor_free_energy:
        free_energy = args.multiplier * energy.mean - entropy.mean
        print(f"FreeEnergy(Beta): {free_energy}")
    elif args.lamda_mode and args.monitor_finite_energy:
        free_energy = -entropy.mean + (args.multiplier**2) * (args.E - energy.mean) ** 2 / 2
        print(f"FreeEnergy(Lamda): {free_energy}")
