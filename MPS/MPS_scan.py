import os

# os.environ["JAX_PLATFORM_NAME"] = "cpu"

import netket as nk
import numpy as np

N = 20
problem = "ising1d"
g = nk.graph.Hypercube(length=N, n_dim=1, pbc=True)
hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
ha = nk.operator.Ising(hilbert=hi, graph=g, h=1.0)

if N <= 20:
    sp_h = ha.to_sparse()
    from scipy.sparse.linalg import eigsh

    eig_vals, eig_vecs = eigsh(sp_h, k=2, which="SA")
    print("eigenvalues with scipy sparse:", eig_vals)

# ma = nk.models.RBM(alpha=1, dtype=float)
D = 10
# from mps_netket import MPSPeriodic
from mps import MPSPeriodic

ma = MPSPeriodic(
    hilbert=hi, graph=g, bond_dim=D, symperiod=True, param_dtype=np.complex128
)
sa = nk.sampler.MetropolisLocal(hi, n_chains=16)

op = nk.optimizer.Sgd(learning_rate=0.1)
sr = nk.optimizer.SR(diag_shift=0.01)
vs = nk.vqs.MCState(sa, ma, n_samples=9216, n_discard_per_chain=100)

gs = nk.VMC(ha, op, variational_state=vs, preconditioner=sr)


log_mps = nk.logging.RuntimeLog()
gs.run(n_iter=100, out=log_mps)

print(vs.n_parameters)
