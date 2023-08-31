import os

dir_path = "/mpcdf/soft/SLE_15/packages/x86_64/cuda/11.6.2/extras/CUPTI"
os.environ["LD_LIBRARY_PATH"] = f"{dir_path}/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")

cpu = False
os.environ["NETKET_MPI"] = "0"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".99"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# cpu = True
# os.environ["JAX_PLATFORM_NAME"] = "cpu"
# os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"


import netket as nk
import netketx as nkx

import jax.numpy as jnp
import numpy as np
import jax


# Problem
multiplier = 0.7
N = 40

dim = 1
pbc = False
# pbc = True

problem = f"Ising{dim}D"
J = 1.0
h = 1.0
params = (J, h)

ha, hi, g = nkx.utils.get_ham_notebook(problem, N, params, pbc)
hi_hi = nk.hilbert.DoubledHilbert(hi)
Egs, Ngs_exact = nkx.utils.get_exact_groundstate(problem, N, params, pbc)
print(Egs)


# VMC
log_mode = False

n_samples = 2048
n_samples_diag = 1024

n_discard_per_chain = None if cpu else 0
n_discard_per_chain_diag = None if cpu else 0

n_chains = 16 if cpu else n_samples
n_chains_diag = 16 if cpu else n_samples_diag

sa, sa_diag, MCMixedState, optimizer = nkx.utils.get_sampler_mixed_notebook(problem, hi, hi_hi, g, n_chains, n_chains_diag, log_mode)


niters = 100

# Optimizer
lr = 0.03
op = nk.optimizer.Adam(lr)
sr = None
# op = nk.optimizer.Sgd(lr)
# sr = nk.optimizer.SR(diag_shift=0.01)


# Model


ma_name = "MPDO"

# from mpdo import MPDOOpen
from netketx.models import MPDOOpen, MPDOPeriodic

ma_class = MPDOPeriodic if pbc else MPDOOpen

param_dtype = jnp.float64

D = 12
Χ = 2
# unroll = N - 2
unroll = 1


ma_mpdo = ma_class(hilbert=hi, bond_dim=D, kraus_dim=Χ, param_dtype=param_dtype, unroll=unroll)
vs_mpdo = MCMixedState(
    sampler=sa,
    model=ma_mpdo,
    n_samples=n_samples,
    n_samples_diag=n_samples_diag,
    sampler_diag=sa_diag,
    n_discard_per_chain=n_discard_per_chain,
    n_discard_per_chain_diag=n_discard_per_chain_diag,
    chunk_size=None,
    # chunk_size_grad=n_samples_diag//2,
)

niters = 100

lr = 0.03
op = nk.optimizer.Adam(lr)
sr = None
# op = nk.optimizer.Sgd(lr)
# sr = nk.optimizer.SR(diag_shift=0.01)

# MPDO

log_mpdo = nk.logging.RuntimeLog()
gs_mpdo = nkx.VMC_Renyi(
    hamiltonian=ha,
    optimizer=op,
    multiplier=multiplier,
    variational_state=vs_mpdo,
    beta_mode=True,
    # monitor_free_energy=True,
    monitor_free_energy=False,
    preconditioner=sr,
)

jax.profiler.start_trace("tmp/jax-trace")
niters = 100
gs_mpdo.run(niters, out=log_mpdo)
jax.profiler.stop_trace()


nkx.utils.plot_logger_energy([log_mpdo], ["MPDO"], title=None)
