import os

# os.environ["JAX_PLATFORM_NAME"] = "cpu"
# cpu = True

os.environ["NETKET_MPI"] = "0"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = ".99"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
cpu = False

import netket as nk
import netketx as nkx

import jax.numpy as jnp
import numpy as np

from netketx.utils import report_time


# Problem
dim = 2
N = 36
# N = 16
# pbc = True
pbc = False

problem = f"Ising{dim}D"
J = 1.0
h = 3.0
params = (J, h)
total_sz = None
sign_rule = None

# problem = f"Heis{dim}D"
# J = 1.0
# params = (J,)
# total_sz = 0
# sign_rule = True

ha, hi, g, ham_name = nkx.utils.get_ham_notebook(problem, N, params, pbc, total_sz, sign_rule)
Egs, Ngs_exact = nkx.utils.get_exact_groundstate(problem, N, params, pbc)
print(f"N={N}, Egs={Egs}")

# VMC
log_mode = False

n_samples = 2048
n_chains = 16 if cpu else n_samples
# n_chains = 16 if cpu else n_samples // 4
n_discard_per_chain = None if cpu else 0

sa, MCState, optimizer = nkx.utils.get_sampler_pure_notebook(problem, hi, g, n_chains, log_mode, total_sz)


lr = 0.01

op = nk.optimizer.Adam(learning_rate=lr)
sr = None

# qgt = optimizer.qgt.QGTJacobianPyTree
# qgt = optimizer.qgt.QGTJacobianDense
# qgt = optimizer.qgt.QGTOnTheFly

# op = nk.optimizer.Sgd(lr)
# sr = optimizer.SR(qgt, diag_shift=0.03)

# Model
from peps import PEPSOpenExact, PEPSOpenExactSVD, PEPSOpenSVD

ma_class, ma_name = PEPSOpenSVD, "PEPSOpenSVD"

D_list = [2]
D_list = [3]
# D_list = [4]

c = 2
Dmax_list = [c*D for D in D_list]

param_dtype = jnp.float64


models = [ma_class(hilbert=hi, bond_dim=D, param_dtype=param_dtype, log_mode=log_mode, Dmax=Dmax) for D, Dmax in zip(D_list, Dmax_list)]
vs_models = [MCState(sa, model, n_samples=n_samples, n_discard_per_chain=n_discard_per_chain) for model in models]

gs_models = [nk.VMC(ha, op, variational_state=vs, preconditioner=sr) for vs in vs_models]

print(*[vs.n_parameters for vs in vs_models], sep="\n")

for idx in range(len(D_list)):
    print(f"\nD={D_list[idx]}")
    for i in range(2):
        with report_time("vs.sample()"):
            vs_models[idx].sample()
            vs_models[idx].samples.block_until_ready()
    for i in range(2):
        with report_time("vs.expect(ham)"):
            energy = vs_models[idx].expect(ha)
    for i in range(2):
        with report_time("vs.expect_and_grad(ha)"):
            _, F = vs_models[idx].expect_and_grad(ha)
    
niters = 500
log_models = [nk.logging.RuntimeLog() for _ in gs_models]
for gs, log in zip(gs_models, log_models):
    gs.run(n_iter=niters, out=log)
    
