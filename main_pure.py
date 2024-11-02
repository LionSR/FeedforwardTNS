import os
import time
import gc

# Initializing Parser
from args_parsers import get_parser_pure

parser = get_parser_pure()
args = parser.parse_args()
print("Parsed Arguments:\n", args, "\n\n")

if args.cpu:
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
else:
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{rank}"
    print(f"GPU in use (rank {rank})")

import netket as nk
import netketx as nkx

import flax


from get_utils import (
    get_obs,
    get_ham,
    get_optimizer,
    get_sampler_pure,
    get_model_pure,
)
from netketx.utils import report_time, ensure_dir, load_latest_variational_state, get_filename

print(f"MPI Nodes: {nk.utils.mpi.n_nodes}, MPI Rank: {nk.utils.mpi.rank}")
from netketx.utils.print import mpi_print as print

args.n_chains_per_rank = args.n_chains // nk.utils.mpi.n_nodes
if nk.utils.mpi.n_nodes > 1 and not args.cpu:
    if args.n_samples // args.n_chains > 1:
        args.n_chains_per_rank = args.n_chains_per_rank * nk.utils.mpi.n_nodes

args.n_discard_per_chain = args.n_samples // args.n_chains + 5

args.dtype = nkx.utils.get_dtype(args.dtype)

# Setting Mode
task_name = "GS"

# Setting Problem
N = args.N
problem = args.problem

ham, hi, lattice, ham_name = get_ham(args, use_jax_ops=True)

# if ham_name == 'CSL2D':
#     args.n_discard_per_chain += 5

print(f"## Problem: {problem}")
print(f"### Hamiltonian: {ham_name}")
print(ham)
if N <= 20:
    evals = nk.exact.lanczos_ed(ham, k=2, compute_eigenvectors=False)
    print("Eigenvalues with lanczos:", evals)
    exact_gs_energy = evals[0]
    print(f"The exact ground-state energy/density are E0={exact_gs_energy} and E0/N={exact_gs_energy/N}")
print(f"Hilbert space: {hi}")

# Setting Observables
print("\n\n### Observables:")
obs = get_obs(problem, ham, hi, lattice, obs_fast=True, use_jax_ops=True)
print(obs.keys())

# Setting Sampler
print("\n\n## Samplers:")
sa, sa_name = get_sampler_pure(hi, lattice, args, ham=ham)
print("Sampler name: ", sa_name)
print(f"Sampler: {sa}")

# Setting Optimizer
print("\n\n## Optimizers:")
op, preconditioner, op_name, op_name_load_from = get_optimizer(args)
print(f"Optimizer name: {op_name}")
print(f"Optimizer: {op}")
print(f"Preconditioner: {preconditioner}")

# Setting Model
print("\n\n## Models:")
ma, ma_name, ma_load_from, ma_name_load_from = get_model_pure(hi, args)
print(f"Model name: {ma_name}")
print(f"Model: {ma}")

# Setting Variational state model
print("\n\n## Variational State:")
MCState = nk.vqs.MCState if args.log_mode else nkx.vqs.MCStatePsi
vs_params = {
    "sampler": sa,
    "n_samples": args.n_samples,
    "n_discard_per_chain": args.n_discard_per_chain,
    "chunk_size": args.chunk_size,
}
vs = MCState(model=ma, **vs_params)
print("Variational State:\n", vs)

# filename
filename = get_filename(ham_name, task_name, ma_name, sa_name, op_name)
print(f"\n\n## The filename is {filename}")

# try to load from a previous run
if args.niters_continue > 0 and not args.evaluate_mode:
    total_continued_niters, vs = load_latest_variational_state(vs, filename, "Data")
    filename = f"{filename}_Continued{total_continued_niters + args.niters_continue}"
    print(f"Continued for {total_continued_niters} iterations.\n Continue for {args.niters_continue} iterations.\n The filename is {filename}")

    args.niters = args.niters_continue
    if args.decrease_lr:
        args.lr = args.lr * 0.3
        args.diag_shift = args.diag_shift * 0.3
        print(f"Decrease learning rate to {args.lr}, and diag_shift to {args.diag_shift}")
    if args.increase_samples:
        vs.n_samples = vs.n_samples * 2
        vs.n_samples_diag = vs.n_samples_diag * 2
        print(f"Increase n_samples to {args.n_samples}, and n_samples_diag to {args.n_samples_diag}")

    if args.lr_continue:
        args.lr = args.lr_continue
        print(f"Learning rate changed to {args.lr}")
    if args.diag_shift_continue:
        args.diag_shift = args.diag_shift_continue
        print(f"Diagonal shift changed to {args.diag_shift}")

    op, preconditioner, op_name, op_name_load_from = get_optimizer(args)
    print(f"New Optimizer name: {op_name}")
    print(f"New Optimizer: {op}")
    print(f"New Preconditioner: {preconditioner}")

fullfilename = f"Data/{filename}"
ensure_dir(fullfilename)

# try to load from a give previous run
if args.filename_loadfrom:
    with open(f"{args.filename_loadfrom}.mpack", "rb") as file:
        vs.variables = flax.serialization.from_bytes(vs.variables, file.read())
        print(f"Loaded from file: {args.filename_loadfrom}")

# try to load from a smaller model
if ma_load_from:
    vs_load_from = MCState(model=ma_load_from, **vs_params)
    print("Variational State to be loaded from:\n", vs_load_from)
    filename_load_from = get_filename(ham_name, task_name, ma_name_load_from, sa_name, op_name_load_from)
    print(f"Loading from {filename_load_from}")

    total_continued_niters, vs_load_from = load_latest_variational_state(vs_load_from, filename_load_from, "Data")
    print(f"Continued for {total_continued_niters} iterations.\n The filename is {filename_load_from}")
    # here we adapt the parameters
    vs_params_enlarged = nkx.utils.load_from_smaller_model_pure(args, vs_load_from.parameters, vs.parameters)
    vs.parameters = vs_params_enlarged

    if args.lr_continue:
        args.lr = args.lr_continue
        print(f"Learning rate changed to {args.lr}")
    if args.diag_shift_continue:
        args.diag_shift = args.diag_shift_continue
        print(f"Diagonal shift changed to {args.diag_shift}")
    elif args.decrease_lr:
        args.lr = args.lr * 0.3
        args.diag_shift = args.diag_shift * 0.3
        print(f"Decrease learning rate to {args.lr}, diag_shift decreased to {args.diag_shift}")

    op, preconditioner, op_name, op_name_load_from = get_optimizer(args)
    print(f"New Optimizer name: {op_name}")
    print(f"New Optimizer: {op}")
    print(f"New Preconditioner: {preconditioner}")


def evaluation_mode(args, vs, filename):
    print("\n\n## Evaluation mode:")
    total_continued_niters, vs = load_latest_variational_state(vs, filename, "Data")
    if total_continued_niters < 0:
        print("File do not exist. Quiting evaluation mode.")
        return None

    if total_continued_niters > 0:
        filename = f"{filename}_Continued{total_continued_niters}"
    print(f"Continued for {total_continued_niters} iterations. \n")
    print(f"The filename is {filename}")

    vs.n_samples = args.n_samples_eval
    vs.chunk_size = args.chunk_size_eval
    print(f"n_samples_eval={args.n_samples_eval}")
    print(f"chunk_size={vs.chunk_size}")

    print("\n### Auto-chunking")
    while True:
        try:
            with report_time("vs.sample()"):
                vs.sample()
                vs.samples.block_until_ready()
            break
        except RuntimeError:
            gc.collect()
            args.n_chains_per_rank = args.n_chains_per_rank // 2
            sa_chunk, sa_name_chunk = get_sampler_pure(hi, lattice, args, ham=ham)
            vs.sampler = sa_chunk
            print(f"n_chains too large, decrease to {vs.sampler.n_chains}")

    while True:
        try:
            energy = vs.expect(ham)
            break
        except RuntimeError:
            gc.collect()
            if vs.chunk_size is None:
                vs.chunk_size = vs.n_samples
            vs.chunk_size = vs.chunk_size // 2
            print(f"Chunk size(Energy) too large, decrease to {vs.chunk_size}")
    print("### Auto-chunking finished")

    print("### Time it")
    with report_time("vs.sample()"):
        vs.sample()
        vs.samples.block_until_ready()
    with report_time("vs.expect(ham)"):
        energy = vs.expect(ham)

    print("\nMeasured quantities")
    obs_vals = {ob: vs.expect(obs[ob]) for ob in obs}
    obs_vals.update({"Energy": energy})
    for ob in obs_vals:
        print(f"{ob}:", obs_vals[ob])

    args_dict = vars(args)
    args_dict.update({"ham_name": ham_name, "task_name": task_name, "ma_name": ma_name, "sa_name": sa_name, "op_name": op_name, "filename": filename})
    nkx.utils.write_data_to_hdf5(obs_vals, args_dict, filename)
    print("Finished writing to hdf5 file")


def optimization_mode(args, vs):
    print("\n\n## Before the optimization")
    print("\n### Auto-chunking")
    while True:
        try:
            with report_time("vs.sample()"):
                vs.sample()
                vs.samples.block_until_ready()
            break
        except RuntimeError:
            gc.collect()
            args.n_chains_per_rank = args.n_chains_per_rank // 2
            sa_chunk, sa_name_chunk = get_sampler_pure(hi, lattice, args, ham=ham)
            vs.sampler = sa_chunk
            print(f"n_chains too large, decrease to {vs.sampler.n_chains}")

    while True:
        try:
            with report_time("vs.expect(ham)"):
                energy = vs.expect(ham)
            break
        except RuntimeError:
            gc.collect()
            if vs.chunk_size is None:
                vs.chunk_size = vs.n_samples
            vs.chunk_size = vs.chunk_size // 2
            print(f"Chunk size(Energy) too large, decrease to {vs.chunk_size}")

    while True:
        try:
            with report_time("vs.expect_and_grad(ham)"):
                _, F = vs.expect_and_grad(ham)
            break
        except RuntimeError:
            gc.collect()
            if vs.chunk_size is None:
                vs.chunk_size = vs.n_samples
            vs.chunk_size = vs.chunk_size // 2
            print(f"Chunk size(Gradient) too large, decrease to {vs.chunk_size}")

    print("Auto-chunking finished\n")

    print("\n### Time it")
    with report_time("vs.sample()"):
        vs.sample()
        vs.samples.block_until_ready()
    with report_time("vs.expect(ham)"):
        energy = vs.expect(ham)
    with report_time("vs.expect_and_grad(ham)"):
        _, F = vs.expect_and_grad(ham)

    print("\n### Initial expectation values")
    print(f"Energy={energy}")

    if args.niters_continue > 0:
        for _ in range(5):
            with report_time("vs.sample()"):
                vs.sample()
                vs.samples.block_until_ready()

    # Setting Driver
    print("\n\n## VMC Driver:")

    gs = nk.VMC(
        hamiltonian=ham,
        optimizer=op,
        variational_state=vs,
        preconditioner=preconditioner,
    )
    print(f"VMC Driver: {gs}")

    print("\n\n## Optimization started\n")

    niters = args.niters
    if args.niters_continue > 0:
        niters = args.niters_continue

    start = time.time()
    gs.run(niters, out=fullfilename, obs=obs, callback=[nkx.callbacks.MonitorAcceptanceRatioPure, nk.callbacks.InvalidLossStopping(patience=10)])
    end = time.time()
    print("The optimization took", end - start, "seconds")

    print("\n## After the optimization")

    print("\n### Final expectation values")
    energy = vs.expect(ham)
    print(f"Energy={energy}")


if args.evaluate_mode:
    obs = get_obs(problem, ham, hi, lattice, obs_fast=False)
    print(obs.keys())
    evaluation_mode(args, vs, filename)
else:
    optimization_mode(args, vs)
