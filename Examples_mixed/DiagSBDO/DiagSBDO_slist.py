import os

os.environ["JAX_PLATFORM_NAME"] = "cpu"
cpu = True

# os.environ["NETKET_MPI"] = "0"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# cpu = False

import netket as nk
import netketx as nkx

from jax import numpy as jnp
import numpy as np

multiplier = 0.4

dim = 2
N = 16
# pbc = True
pbc = False

problem = f"Ising{dim}D"
J = 1.0
h = 3.0
params = (J, h)
total_sz = None
sign_rule = None

ha, hi, g = nkx.utils.get_ham_notebook(problem, N, params, pbc, total_sz, sign_rule)
hi_hi = nk.hilbert.DoubledHilbert(hi)
Egs, Ngs_exact = nkx.utils.get_exact_groundstate(problem, N, params, pbc)

log_mode = False

n_samples = 2048
n_samples_diag = 1024

n_discard_per_chain = None if cpu else 0
n_discard_per_chain_diag = None if cpu else 0

n_chains = 16 if cpu else n_samples
n_chains_diag = 16 if cpu else n_samples_diag

sa, sa_diag, MCMixedState = nkx.utils.get_sampler_mixed_notebook(problem, hi, hi_hi, g, n_chains, n_chains_diag, log_mode)

niters = 200

lr = 0.03

op = nk.optimizer.Sgd(lr)
sr = nkx.optimizer.SR(diag_shift=0.01)

# op = nk.optimizer.Adam(lr)
# sr = None

ma_name = "DiagSBDO"

# from sbdo_diag import DiagSBDO as DiagSBDO
from sbdo_diag import DiagSBDO_take as DiagSBDO

# from sbdo_diag import DiagSBDO_take2 as DiagSBDO

ma_class = DiagSBDO

param_dtype = jnp.float64

D = 2
Χ = 2

num_strings_list = nkx.utils.generate_powers_of_2(2 * N)

models = [
    ma_class(hilbert=hi, bond_dim=D, kraus_dim=Χ, num_strings=num_strings, param_dtype=param_dtype, log_mode=False)
    for num_strings in num_strings_list
]

vs_models = [
    MCMixedState(
        sampler=sa,
        model=ma,
        n_samples=n_samples,
        n_samples_diag=n_samples_diag,
        sampler_diag=sa_diag,
        n_discard_per_chain=n_discard_per_chain,
        n_discard_per_chain_diag=n_discard_per_chain_diag,
        chunk_size=None,
    )
    for ma in models
]

gs_models = [
    nkx.VMC_Renyi(ha, op, multiplier=multiplier, variational_state=vs, beta_mode=True, monitor_free_energy=True, preconditioner=sr)
    for vs in vs_models
]

print(*[vs.n_parameters for vs in vs_models], sep="\n")

log_models = [nk.logging.RuntimeLog() for _ in gs_models]
for gs, log in zip(gs_models, log_models):
    gs.run(n_iter=niters, out=log)
