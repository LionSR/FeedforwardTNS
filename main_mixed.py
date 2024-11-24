import os
import time
import gc

from args_parsers import get_parser_mixed

parser = get_parser_mixed()
args = parser.parse_args()

if args.cpu:
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
else:
    os.environ["JAX_PLATFORM_NAME"] = "gpu"
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    # if "CUDA_VISIBLE_DEVICES" not in os.environ:
    #     os.environ["CUDA_VISIBLE_DEVICES"] = f"{rank}"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{rank}"
    print(f"GPU in use (rank {rank})")

import netket as nk
import netketx as nkx

import numpy as np
import flax

from get_utils import (
    get_obs,
    get_ham,
    get_optimizer,
    get_sampler_mixed,
    get_model_mixed,
    get_mixed_task_name,
)
from netketx.utils import report_time, ensure_dir, load_latest_variational_state, get_filename

print(f"MPI Nodes: {nk.utils.mpi.n_nodes}, MPI Rank: {nk.utils.mpi.rank}")
from netketx.utils.print import mpi_print as print

# Initializing Parser

print("Parsed Arguments:\n", args, "\n\n")

args.n_chains_per_rank = args.n_chains // nk.utils.mpi.n_nodes
args.n_chains_per_rank_diag = args.n_chains_per_rank if args.n_chains_diag == 0 else args.n_chains_diag // nk.utils.mpi.n_nodes
args.n_chains_diag = args.n_chains_per_rank_diag * nk.utils.mpi.n_nodes
if nk.utils.mpi.n_nodes > 1 and not args.cpu:
    if args.n_samples // args.n_chains > 1:
        args.n_chains_per_rank = args.n_chains_per_rank * nk.utils.mpi.n_nodes
    if args.n_samples_diag // args.n_chains_diag > 1:
        args.n_chains_per_rank_diag = args.n_chains_per_rank_diag * nk.utils.mpi.n_nodes

args.n_discard_per_chain = args.n_samples // args.n_chains - 1
args.n_discard_per_chain_diag = args.n_samples_diag // args.n_chains_diag - 1

args.dtype = nkx.utils.get_dtype(args.dtype)

# Setting Mode
args, task_name, task_name_previous = get_mixed_task_name(args)

# Setting Problem
N = args.N
problem = args.problem

ham, hi, lattice, ham_name = get_ham(args, use_jax_ops=True)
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

# Setting Observables
print("\n\n### Observables:")
obs = get_obs(problem, ham, hi, lattice, obs_fast=True)
print(obs.keys())

# Setting Sampler
print("\n\n## Samplers:")
sa, sa_diag, sa_name = get_sampler_mixed(hi, hi_hi, lattice, args, ham=ham)
print("Sampler name: ", sa_name)
print(f"Offdiagonal sampler: {sa}")
print(f"Diagonal sampler: {sa_diag}")

# Setting Optimizer
print("\n\n## Optimizers:")
op, preconditioner, op_name, op_name_load_from = get_optimizer(args)
print(f"Optimizer name: {op_name}")
print(f"Optimizer: {op}")
print(f"Preconditioner: {preconditioner}")

# Setting Model
print("\n\n## Models:")
ma, ma_name, ma_load_from, ma_name_load_from = get_model_mixed(hi, args)
print(f"Model name: {ma_name}")
print(f"Model: {ma}")

# Setting Variational state model
print("\n\n## Variational State:")
MCMixedState = nkx.vqs.MCMixedState if args.log_mode else nkx.vqs.MCMixedStateRho
vs_params = {
    "sampler": sa,
    "sampler_diag": sa_diag,
    "n_samples": args.n_samples,
    "n_samples_diag": args.n_samples_diag,
    "n_discard_per_chain": args.n_discard_per_chain,
    "n_discard_per_chain_diag": args.n_discard_per_chain_diag,
    "chunk_size": args.chunk_size,
    "chunk_size_grad": args.chunk_size_grad,
    "chunk_size_entropy": args.chunk_size_entropy,
}
vs = MCMixedState(model=ma, **vs_params)
print("Offdiagonal Variational State:\n", vs)
print("Diagonal Variational State:\n", vs.diagonal)

flag_gs = True

# filename
filename = get_filename(ham_name, task_name, ma_name, sa_name, op_name)
print(f"\n\n## The filename is {filename}")

if args.start_from_identity:
    print("Starting from identity variational state")
    params_iden = nkx.utils.identity_initializer(args, vs.parameters)
    vs.parameters = params_iden

# try to load from a previous run with a slightly different betas
if task_name_previous != task_name:
    filename_previous = get_filename(ham_name, task_name_previous, ma_name, sa_name, op_name)
    total_continued_niters, vs = load_latest_variational_state(vs, filename_previous, "Data")
    print(f"Continued for {total_continued_niters} iterations.\n The previous filename is {filename_previous}")
    if total_continued_niters < 0:
        flag_gs = False

# try to load from a previous run with the same beta
if args.niters_continue > 0 and not args.evaluate_mode:
    total_continued_niters, vs = load_latest_variational_state(vs, filename, "Data")
    filename = f"{filename}_Continued{total_continued_niters + args.niters_continue}"
    print(f"Continued for {total_continued_niters} iterations.\n Continue for {args.niters_continue} iterations.\n The filename is {filename}")

    args.niters = args.niters_continue

    if total_continued_niters < 0:
        flag_gs = False

    if args.lr_continue:
        args.lr = args.lr_continue
        print(f"Learning rate changed to {args.lr}")
    if args.diag_shift_continue:
        args.diag_shift = args.diag_shift_continue
        print(f"Diagonal shift changed to {args.diag_shift}")
    elif args.decrease_lr:
        args.lr = args.lr * 0.3
        # args.diag_shift = args.diag_shift * 0.3
        print(f"Decrease learning rate to {args.lr}, diag_shift decreased to {args.diag_shift}")

    op, preconditioner, op_name, op_name_load_from = get_optimizer(args)
    print(f"New Optimizer name: {op_name}")
    print(f"New Optimizer: {op}")
    print(f"New Preconditioner: {preconditioner}")

fullfilename = f"Data/{filename}"
ensure_dir(fullfilename)

# try to load from a given previous run
if args.filename_loadfrom:
    with open(f"{args.filename_loadfrom}.mpack", "rb") as file:
        vs.variables = flax.serialization.from_bytes(vs.variables, file.read())
        print(f"Loaded from file: {args.filename_loadfrom}")

# try to load from a smaller model
if ma_load_from:
    vs_load_from = MCMixedState(model=ma_load_from, **vs_params)
    print("Offdiagonal Variational State to be loaded from:\n", vs_load_from)
    filename_load_from = get_filename(ham_name, task_name_previous, ma_name_load_from, sa_name, op_name_load_from)
    print(f"Loading from {filename_load_from}")

    total_continued_niters, vs_load_from = load_latest_variational_state(vs_load_from, filename_load_from, "Data")
    print(f"Continued for {total_continued_niters} iterations.\n The previous filename is {filename_load_from}")
    # here we adapt the parameters
    vs_params_enlarged = nkx.utils.load_from_smaller_model_mixed(args, vs_load_from.parameters, vs.parameters)
    vs.parameters = vs_params_enlarged

    if total_continued_niters < 0:
        flag_gs = False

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

    vs.n_samples_diag = args.n_samples_diag_eval
    vs.n_discard_per_chain_diag = args.n_samples_diag_eval // args.n_chains_diag
    print(f"vs.n_discard_per_chain_diag: {vs.n_discard_per_chain_diag}")

    vs.chunk_size = args.chunk_size_eval
    vs.chunk_size_entropy = args.chunk_size_entropy_eval
    print(f"n_samples_diag: {vs.n_samples_diag}\nchunk_size: {vs.chunk_size}\nchunk_size_entropy: {vs.chunk_size_entropy}")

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
            sa_chunk, sa_diag_chunk, sa_name_chunk = get_sampler_mixed(hi, hi_hi, lattice, args, ham=ham)
            vs.sampler = sa_chunk
            print(f"n_chains too large, decrease to {vs.sampler.n_chains}")

    while True:
        try:
            with report_time("vs.sample_diag()"):
                vs.diagonal.sample()
                vs.diagonal.samples.block_until_ready()
            break
        except RuntimeError:
            gc.collect()
            args.n_chains_per_rank_diag = args.n_chains_per_rank_diag // 2
            sa_chunk, sa_diag_chunk, sa_name_chunk = get_sampler_mixed(hi, hi_hi, lattice, args, ham=ham)
            vs.diagonal.sampler = sa_diag_chunk
            print(f"n_chains_diag too large, decrease to {vs.diagonal.sampler.n_chains}")

    while True:
        try:
            with report_time("vs.expect(ham)"):
                energy = vs.expect(ham)
            break
        except RuntimeError:
            gc.collect()
            if vs.chunk_size is None:
                vs.chunk_size = vs.n_samples_diag
            vs.chunk_size = vs.chunk_size // 2
            print(f"Chunk size(Energy) too large, decrease to {vs.chunk_size}")

    while True:
        try:
            with report_time("vs.entropy()"):
                entropy, purity = vs.entropy()
            break
        except RuntimeError:
            gc.collect()
            vs.chunk_size_entropy = vs.chunk_size_entropy // 2
            print(f"Chunk size(Entropy) too large, decrease to {vs.chunk_size_entropy}")

    print("\n")
    print("\n### Auto-chunking finished")

    with report_time("vs.sample()"):
        vs.sample()
        vs.samples.block_until_ready()
    with report_time("vs.sample_diag()"):
        vs.diagonal.sample()
        vs.diagonal.samples.block_until_ready()

    print("Measured quantities")
    obs_vals = {ob: vs.expect(obs[ob]) for ob in obs}

    obs_vals.update({"Energy": energy})
    obs_vals.update({"Entropy": entropy, "Purity": purity})
    if args.beta_mode:
        free_energy_mean = args.multiplier * energy.mean - entropy.mean
        free_energy_error_of_mean = np.sqrt((args.multiplier * energy.error_of_mean) ** 2 + (entropy.error_of_mean) ** 2)
        free_energy_stats = nk.stats.Stats(
            free_energy_mean,
            free_energy_error_of_mean,
            energy.variance,
            energy.tau_corr,
            energy.R_hat,
        )
        print(f"FreeEnergy (Beta): {free_energy_stats}")
        obs_vals.update({"FreeEnergy": free_energy_stats})
    elif args.lamda_mode:
        free_energy_mean = (args.multiplier**2) * (args.E - energy.mean) ** 2 / 2 - entropy.mean
        free_energy_error_of_mean = np.sqrt(
            (args.multiplier**2 * (args.E - energy.error_of_mean) * energy.error_of_mean) ** 2 + (entropy.error_of_mean) ** 2
        )
        free_energy_stats = nk.stats.Stats(
            free_energy_mean,
            free_energy_error_of_mean,
            energy.variance,
            energy.tau_corr,
            energy.R_hat,
        )
        print(f"FreeEnergy (Lamda): {free_energy_stats}")
        obs_vals.update({"FreeEnergy": free_energy_stats})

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
            sa_chunk, sa_diag_chunk, sa_name_chunk = get_sampler_mixed(hi, hi_hi, lattice, args, ham=ham)
            vs.sampler = sa_chunk
            print(f"n_chains too large, decrease to {vs.sampler.n_chains}")

    while True:
        try:
            with report_time("vs.sample_diag()"):
                vs.diagonal.sample()
                vs.diagonal.samples.block_until_ready()
            break
        except RuntimeError:
            gc.collect()
            args.n_chains_per_rank_diag = args.n_chains_per_rank_diag // 2
            sa_chunk, sa_diag_chunk, sa_name_chunk = get_sampler_mixed(hi, hi_hi, lattice, args, ham=ham)
            vs.diagonal.sampler = sa_diag_chunk
            print(f"n_chains_diag too large, decrease to {vs.diagonal.sampler.n_chains}")

    while True:
        try:
            with report_time("vs.expect(ham)"):
                energy = vs.expect(ham)
            break
        except RuntimeError:
            gc.collect()
            if vs.chunk_size is None:
                vs.chunk_size = vs.n_samples_diag
            vs.chunk_size = vs.chunk_size // 2
            print(f"Chunk size(Energy) too large, decrease to {vs.chunk_size}")

    if args.monitor_entropy or args.monitor_free_energy or args.monitor_finite_energy:
        while True:
            try:
                with report_time("vs.entropy()"):
                    entropy, purity = vs.entropy()
                break
            except RuntimeError:
                gc.collect()
                if vs.chunk_size_entropy is None:
                    vs.chunk_size_entropy = vs.n_samples_diag // 2
                vs.chunk_size_entropy = vs.chunk_size_entropy // 2
                print(f"Chunk size(Entropy) too large, decrease to {vs.chunk_size_entropy}")

    while True:
        try:
            if args.beta_mode:
                with report_time("vs.free_energy_and_grad(ham, args.multiplier)"):
                    _, grad_free_energy = vs.free_energy_and_grad(ham, args.multiplier)
            elif args.lamda_mode:
                with report_time("vs.finite_energy_and_grad(ham, args.multiplier, args.E)"):
                    _, grad_finite_energy = vs.finite_energy_and_grad(ham, args.multiplier, args.E)
            break
        except RuntimeError:
            gc.collect()
            if vs.chunk_size_grad is None:
                vs.chunk_size_grad = vs.n_samples_diag
            vs.chunk_size_grad = vs.chunk_size_grad // 2
            print(f"Chunk size(freeEnergy_grad) too large, decrease to {vs.chunk_size_grad}")
    print("Auto-chunking finished\n")

    print("### Time it")
    with report_time("vs.sample()"):
        vs.sample()
        vs.samples.block_until_ready()
    with report_time("vs.sample_diag()"):
        vs.diagonal.sample()
        vs.diagonal.samples.block_until_ready()
    with report_time("vs.expect(ham)"):
        energy = vs.expect(ham)
    if args.monitor_entropy or args.monitor_free_energy or args.monitor_finite_energy:
        with report_time("vs.entropy()"):
            entropy, purity = vs.entropy()
    if args.beta_mode:
        with report_time("vs.free_energy_and_grad(ham, args.multiplier)"):
            _, grad_free_energy = vs.free_energy_and_grad(ham, args.multiplier)
    elif args.lamda_mode:
        with report_time("vs.finite_energy_and_grad(ham, args.multiplier, args.E)"):
            _, grad_finite_energy = vs.finite_energy_and_grad(ham, args.multiplier, args.E)
    print("\n")

    for i in range(2):
        with report_time("vs.entropy_grad()"):
            grad_entropy = vs.entropy_grad()

    if args.niters_continue > 0:
        for _ in range(10):
            with report_time("vs.sample()"):
                vs.sample()
                vs.samples.block_until_ready()
            with report_time("vs.sample_diag()"):
                vs.diagonal.sample()
                vs.diagonal.samples.block_until_ready()


    print("\n### Initial expectation values")
    print(f"Energy={energy}")
    if args.monitor_entropy or args.monitor_free_energy or args.monitor_finite_energy:
        print(f"Entropy={entropy}, Purity={purity}")
        if args.beta_mode:
            free_energy = args.multiplier * energy.mean - entropy.mean
            print(f"FreeEnergy (Beta): {free_energy}")
        elif args.lamda_mode:
            free_energy = (args.multiplier**2) * (args.E - energy.mean) ** 2 / 2 - entropy.mean
            print(f"FreeEnergy (Lamda): {free_energy}")

    # Setting Driver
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
    print(f"VMC Driver: {gs}")

    print("\n\n## Optimization started\n")

    niters = args.niters
    if args.niters_continue > 0:
        niters = args.niters_continue

    start = time.time()
    # gs.run(niters, out=fullfilename, obs=obs, callback=[nkx.callbacks.MonitorAcceptanceRatioMixed, nk.callbacks.InvalidLossStopping(patience=10)])
    gs.run(niters, out=fullfilename, obs=obs, callback=[nkx.callbacks.MonitorAcceptanceRatioMixed])
    end = time.time()
    print("The optimization took", end - start, "seconds")

    print("\n## After the optimization")

    print("\n### Final expectation values")
    energy = vs.expect(ham)
    print(f"Energy={energy}")
    if args.monitor_entropy or args.monitor_free_energy or args.monitor_finite_energy:
        entropy, purity = vs.entropy()
        print(f"Entropy={entropy}, Purity={purity}")
        if args.beta_mode:
            free_energy = args.multiplier * energy.mean - entropy.mean
            print(f"FreeEnergy (Beta): {free_energy}")
        elif args.lamda_mode:
            free_energy = -entropy.mean + (args.multiplier**2) * (args.E - energy.mean) ** 2 / 2
            print(f"FreeEnergy (Lamda): {free_energy}")


if args.evaluate_mode:
    obs = get_obs(problem, ham, hi, lattice, obs_fast=False)
    evaluation_mode(args, vs, filename)
elif flag_gs:
    optimization_mode(args, vs)
