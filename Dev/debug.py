import os, json, time

os.environ["JAX_PLATFORM_NAME"] = "cpu"
import jax
import jax.numpy as jnp
import numpy as np
import netket as nk
import netketx as nkx
import math

# Problem
N = 4
problem = "ising1d"
g = nk.graph.Hypercube(length=N, n_dim=1, pbc=False)
hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
hi_hi = nk.hilbert.DoubledHilbert(hi)
ham = nk.operator.Ising(hilbert=hi, graph=g, h=1.0)

if N <= 20:
    sp_h = ham.to_sparse()
    from scipy.sparse.linalg import eigsh

    eig_vals, eig_vecs = eigsh(sp_h, k=2, which="SA")
    print("eigenvalues with scipy sparse:", eig_vals)

# VMC
op = nk.optimizer.Sgd(learning_rate=0.1)
sr = nk.optimizer.SR(diag_shift=0.01)
sa = nk.sampler.MetropolisLocal(hi_hi)

n_samples = 128
n_samples_diag = 64

# sa = nk.sampler.MetropolisSampler(hi_hi, CustomLocalRule())
sa = nk.sampler.MetropolisLocal(hi_hi)
sa_diag = nk.sampler.MetropolisLocal(hi)

# Models
from netketx.vqs import MCMixedStateThermalJIT

from netketx.models import MPDOOpen_triangle

D = 4
Χ = 2
# ma_mpdo = MPDOOpen_suboptimal(hilbert=hi, bond_dim=D, kraus_dim=Χ, symperiod=N, param_dtype=np.complex128)
ma_mpdo = MPDOOpen(
    hilbert=hi, bond_dim=D, kraus_dim=Χ, param_dtype=np.complex128
)

vs_mpdo = MCMixedStateThermalJIT(
    sa,
    ma_mpdo,
    n_samples=n_samples,
    n_samples_diag=n_samples_diag,
    sampler_diag=sa_diag,
    # n_discard_per_chain=0,
    # n_discard_per_chain_diag=0,
)

vs_mpdo.expect(ham)

print(vs_mpdo.expect(ham))

print(vs_mpdo.expect_and_grad(ham))
