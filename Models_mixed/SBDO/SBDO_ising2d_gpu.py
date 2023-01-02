import os, json, time

# os.environ["JAX_PLATFORM_NAME"] = "cpu"
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
import math
import matplotlib.pyplot as plt

import jax
from jax import tree_map
from jax import numpy as jnp
from functools import partial

import netket as nk
from netket.operator.spin import sigmax, sigmaz, sigmay
from netket import jax as nkjax

from exact_functions import entropy_exact_vstate

from mc_free_energy_grad import free_energy_and_grad
from mc_entropy_grad import entropy_grad
from mc_expect_grad import expect_and_grad

from vmc_mixed import VMC_Mixed
from mc_entropy import entropy_sample
from mc_entropy import entropy_offdiagonal_sample

import flax

from epdo import EPDO_


L = 4
N = L * L
problem = "ising2d"
pbc = False
# pbc = True;
J = 1.0
h = -3.0
invT = 0.4
multiplier = 0.4
method = "SPDO"
g = nk.graph.Hypercube(length=L, n_dim=2, pbc=pbc)
hi = nk.hilbert.Spin(s=1 / 2, N=g.n_nodes)
hi_hi = nk.hilbert.DoubledHilbert(hi)
ham = nk.operator.Ising(hilbert=hi, graph=g, J=J, h=h)

sp_h = ham.to_sparse()
sp_h.shape
from scipy.sparse.linalg import eigsh

eig_vals, eig_vecs = eigsh(sp_h, k=2, which="SA")
print("eigenvalues with scipy sparse:", eig_vals)

from metropolis_rules import CustomLocalRule

print("Using Custom Local sampler")

# sa = nk.sampler.MetropolisSampler(hi_hi, CustomLocalRule(), n_chains=16)
# sa_diag = nk.sampler.MetropolisLocal(hi, n_chains=16)


sa = nk.sampler.MetropolisSampler(hi_hi, CustomLocalRule(), n_chains=2048)
sa_diag = nk.sampler.MetropolisLocal(hi, n_chains=1024)

# sa = nk.sampler.MetropolisLocal(hi_hi, n_chains=2048)
# sa_diag = nk.sampler.MetropolisLocal(hi, n_chains=1024)

from mpdo import MPDOPeriodic, MPDOOpen, MPDOOpen_triangle

D = 4
d = 2
if pbc:
    ma_mpdo = MPDOPeriodic(
        hilbert=hi, bond_dim=D, kraus_dim=d, symperiod=True, param_dtype=np.complex128
    )
else:
    # ma_mpdo = MPDOOpen(hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128)
    ma_mpdo = MPDOOpen_triangle(
        hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128
    )


n_samples = 2048
n_samples_diag = 1024
# n_samples = 1024; n_samples_diag = 512;

# vs_mpdo = nk.vqs.MCMixedState(sa, ma_mpdo, n_samples=n_samples, n_samples_diag=n_samples_diag,
#                               sampler_diag=sa_diag)

ma_rbm = nk.models.NDM(alpha=1.0, beta=1.0)

vs_rbm = nk.vqs.MCMixedState(
    sa, ma_rbm, n_samples=n_samples, n_samples_diag=n_samples_diag, sampler_diag=sa_diag
)

vs_mpdo = nk.vqs.MCMixedState(
    sa,
    ma_mpdo,
    n_samples=n_samples,
    n_samples_diag=n_samples_diag,
    sampler_diag=sa_diag,
    n_discard_per_chain=0,
    n_discard_per_chain_diag=0,
)


print(vs_mpdo.n_parameters)
print(vs_rbm.n_parameters)

lr = 0.1
op = nk.optimizer.Sgd(lr)
sr = nk.optimizer.SR(diag_shift=0.01)

# lr = 0.05
# op = nk.optimizer.Adam(lr)
# sr = None

from netket.operator.spin import sigmax, sigmay, sigmaz

mx_tot = sum([sigmax(hi, i) for i in range(N)])
mz_tot = sum([sigmaz(hi, i) for i in range(N)])
obs = {"mz_tot": mz_tot, "mx_tot": mx_tot, "energy": ham}


ordering0 = np.concatenate([np.arange(N), np.arange(N) + N])
a = np.arange(N).reshape([L, L])
a[1::2, :] = a[1::2, ::-1]
b1 = a.flatten()
b2 = b1 + 16
ordering1 = np.concatenate([b1, b2])
ordering1

a = np.arange(N).reshape([L, L])
a[1::2, :] = a[1::2, ::-1]
a = a.transpose()
b1 = a.flatten()
b2 = b1 + 16
ordering2 = np.concatenate([b1, b2])
ordering2

b1 = np.fliplr(ordering1[:16].reshape(4, 4)).flatten()
b2 = b1 + 16
ordering3 = np.concatenate([b1, b2])
ordering3

b1 = np.flipud(ordering2[:16].reshape(4, 4)).flatten()
b2 = b1 + 16
ordering4 = np.concatenate([b1, b2])
ordering4


import math
from flax import linen as nn
from jax.nn.initializers import normal
from netket.utils.types import DType, Array, NNInitFunc
from netket.hilbert import AbstractHilbert
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, Union

PaddingLike = Union[str, int, Sequence[Union[int, Tuple[int, int]]]]


class SBDO(nn.Module):
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPDO tensors."""
    kraus_dim: int
    """Virtual dimension of the MPDO tensors."""
    param_dtype: DType = jnp.complex128
    """The dtype of the weights."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    """Initializer for the weights."""
    # ordering: Array

    @nn.compact
    def __call__(self, x: Array):
        #         mpdo1 = MPDOOpen_triangle(hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128)
        #         mpdo2 = MPDOOpen_triangle(hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128)
        #         mpdo3 = MPDOOpen_triangle(hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128)
        #         mpdo4 = MPDOOpen_triangle(hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128)

        mpdo1 = MPDOPeriodic(
            hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128
        )
        mpdo2 = MPDOPeriodic(
            hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128
        )
        mpdo3 = MPDOPeriodic(
            hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128
        )
        mpdo4 = MPDOPeriodic(
            hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128
        )

        if len(x.shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)

        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        x1 = x[:, ordering1]
        x2 = x[:, ordering2]
        x3 = x[:, ordering3]
        x4 = x[:, ordering4]
        # return mpdo1(x1) + mpdo3(x3)
        return mpdo1(x1) + mpdo2(x2) + mpdo3(x3) + mpdo4(x4)


ma_sbdo = SBDO(hilbert=hi, bond_dim=D, kraus_dim=d, param_dtype=np.complex128)
vs_sbdo = nk.vqs.MCMixedState(
    sa,
    ma_sbdo,
    n_samples=n_samples,
    n_samples_diag=n_samples_diag,
    sampler_diag=sa_diag,
    n_discard_per_chain=0,
    n_discard_per_chain_diag=0,
)


print(vs_sbdo.n_parameters)
niters = 200

log_sbdo = nk.logging.RuntimeLog()
# gs_mpdo = VMC_Mixed(ham, op, beta_mode = True,  variational_state=vs_mpdo, multiplier=invT,
#                entropy_mode = False, monitor_free_energy=False, preconditioner=sr)
gs_sbdo = VMC_Mixed(
    ham,
    op,
    beta_mode = True, 
    variational_state=vs_sbdo,
    multiplier=invT,
    entropy_mode=False,
    monitor_free_energy=True,
    preconditioner=sr,
)

gs_sbdo.run(niters, out=log_sbdo, obs=obs)
