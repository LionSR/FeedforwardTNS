import os, json, time
os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np
import math

from jax import numpy as jnp
import netket as nk
import netketx as nkx
import flax

print(f"mpi.n_nodes={nk.utils.mpi.n_nodes}, mpi.rank={nk.utils.mpi.rank}",)

## Parameters
import argparse
parser = argparse.ArgumentParser()


### Hamiltonian parameters
parser.add_argument("--n", required=False, type=int, default=10, dest="N", help="system size")
parser.add_argument("--problem", required=False, type=str, default="niIsing", dest="problem", help="problem Hamiltonian: Ising, niIsing",
)
parser.add_argument(
    "--h",
    required=False,
    type=float,
    default=1.0,
    dest="h",
    help="h of the transverse field Ising model",
)
parser.add_argument(
    "--J", required=False, type=float, default=1.0, dest="J", help="J of Ising model"
)
parser.add_argument(
    "--hx",
    required=False,
    type=float,
    default=-1.05,
    dest="hx",
    help="hx of the non-integrable Ising model",
)
parser.add_argument(
    "--hz",
    required=False,
    type=float,
    default=0.5,
    dest="hz",
    help="hz of the non-integrable Ising model",
)
parser.add_argument(
    "--signrule",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="signrule",
    help="sign rule",
)
parser.add_argument(
    "--totalsz",
    required=False,
    type=lambda x: float(x),
    default=None,
    dest="totalsz",
    help="constraint totalsz = 0 (0) or not (None)",
)
parser.add_argument(
    "--pbc",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="pbc",
    help="pbc(true) or apc(false)",
)

### Variational state parameters: EPDO
parser.add_argument(
    "--width",
    required=False,
    type=int,
    default=2,
    dest="width",
    help="width of EP kernel",
)
parser.add_argument(
    "--strides",
    required=False,
    type=int,
    default=1,
    dest="strides",
    help="strides of EP kernel",
)
parser.add_argument(
    "--dilation",
    required=False,
    type=int,
    default=1,
    dest="dilation",
    help="dilation of EP kernel",
)
parser.add_argument(
    "--kraus_dim",
    required=False,
    type=int,
    default=3,
    dest="kraus_dim",
    help="kraus_dim of EP kernel",
)

parser.add_argument(
    "--sym",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="sym",
    help="symmetric NDM",
)

### Sampler parameters
parser.add_argument(
    "--nsamples",
    required=False,
    type=int,
    default=4096,
    dest="n_samples",
    help="number of samples",
)
parser.add_argument(
    "--nsamplesdiag",
    required=False,
    type=int,
    default=2048,
    dest="n_samples_diag",
    help="number of diagonal samples",
)
parser.add_argument(
    "--nchains",
    required=False,
    type=int,
    default=16,
    dest="n_chains",
    help="number of chains per rank",
)

parser.add_argument(
    "--custom_sampler",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=True,
    dest="custom",
    help="customized MetropolosLocal sampler",
)
parser.add_argument(
    "--exchange_sampler",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="exchange",
    help="MetropolosExchange sampler",
)
parser.add_argument(
    "--hamiltonian_sampler",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="hamiltonian",
    help="MetropolosHamiltonian sampler",
)
parser.add_argument(
    "--hamiltonian_diagsampler",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="hamiltoniandiag",
    help="MetropolosHamiltonian diagonal sampler",
)
parser.add_argument(
    "--exact_sampler",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="exact",
    help="Exact sampler",
)
parser.add_argument(
    "--twolocaldiag_sampler",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="twolocaldiag",
    help="Using two local diagnoal sampler",
)

## Optimizer parameters
parser.add_argument(
    "--lr", required=False, type=float, default=0.03, dest="lr", help="learning rate"
)
parser.add_argument(
    "--niters",
    required=False,
    type=int,
    default=5,
    dest="n_iters",
    help="Number of iterations",
)
parser.add_argument(
    "--sr",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=True,
    dest="sr",
    help="stochastif reconfiguration",
)
parser.add_argument(
    "--sgd",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="sgd",
    help="stochastif gradient descent",
)
parser.add_argument(
    "--diagshift",
    required=False,
    type=float,
    default=0.01,
    dest="diag_shift",
    help="diag_shift in the stochastic reconfiguration",
)

### beta mode
parser.add_argument(
    "--tenbeta",
    required=False,
    type=float,
    default=5,
    dest="tenbeta",
    help="10 * beta (1/tempeature)",
)
parser.add_argument(
    "--hundredbeta",
    required=False,
    type=float,
    default=-1,
    dest="hundredbeta",
    help="100 * beta (1/tempeature)",
)
parser.add_argument(
    "--monitorfreeenergy",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="monitor_free_energy",
    help="monitor free_energy (True) or not (False, default)",
)

### lamda mode
parser.add_argument(
    "--monitorfiniteenergy",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="monitor_finite_energy",
    help="monitor finite energy (True) or not (False, default)",
)
parser.add_argument(
    "--energydensity",
    required=False,
    type=float,
    default=5,
    dest="energy",
    help=" minus targeted energy",
)
parser.add_argument(
    "--ten_energy_density",
    required=False,
    type=float,
    default=5,
    dest="ten_energy_density",
    help="minus 10 * targeted energy",
)
parser.add_argument(
    "--lamda",
    required=False,
    type=float,
    default=1001,
    dest="lamda",
    help="lagrange multiplier",
)

## Parser
args = parser.parse_args()
print(args)

### Hamiltonian 
problem = args.problem
N = args.N
total_sz = args.totalsz
pbc = args.pbc
sign_rule = args.signrule

### Variational state: EPDO
width = args.width
strides = args.strides
dilation = args.dilation
kraus_dim = args.kraus_dim
sym = args.sym

### Sampler
n_samples = args.n_samples
n_samples_diag = args.n_samples_diag
n_chains = args.n_chains
n_chains_per_rank = n_chains // nk.utils.mpi.n_nodes

customSampler = args.custom
hamiltonianSampler = args.hamiltonian
hamiltonianDiagSampler = args.hamiltoniandiag
exchangeSampler = args.exchange
exactSampler = args.exact
exactMode = args.exact_mode
twolocaldiagSampler = args.twolocaldiag

### Optimizer
lr = args.lr
n_iters = args.n_iters
preconditioner = args.sr
sgd = args.sgd
diag_shift = args.diag_shift

### beta mode
monitor_entropy = args.monitor_entropy
monitor_free_energy = args.monitor_free_energy
if args.hundredbeta > 0:
    invT = args.hundredbeta / 100.0
else:
    invT = args.tenbeta / 10.0

### lamda mode
lamda = args.lamda
monitor_finite_energy = args.monitor_finite_energy

if args.ten_energy_density >= 0:
    E_density = -args.ten_energy_density / 10.0
    E = -args.ten_energy_density / 10.0 * N
else:
    E_density = -args.energy / N
    E = -args.energy

if lamda == 1001:
    print("beta mode")
    task = "invT"
    multiplier = invT
else:
    print("lamda mode")
    task = "lamda"
    multiplier = lamda


### Problem
hi = nk.hilbert.Spin(s=1 / 2, N=N)
if problem == "niIsing":
    lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=pbc)
    ham, hi = nk.operator.quantum_ising(N, hx=args.hx, hz=args.hz, J=args.J, pbc=pbc)
elif problem == "Ising":
    lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=total_sz)
    ham = nk.operator.Ising(hilbert=hi, graph=lattice, J=args.J, h=args.h)
elif problem == "Ising2D":
    L = math.isqrt(N)
    lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=total_sz)
    ham = nk.operator.Ising(hilbert=hi, graph=lattice, J=args.J, h=args.h)
elif problem == "Heis1D":
    lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=total_sz)
    ham = nk.operator.Heisenberg(
        hilbert=hi, graph=lattice, sign_rule=sign_rule, J=args.J
    )
elif problem == "Heis2D":
    L = math.isqrt(N)
    lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=total_sz)
    ham = nk.operator.Heisenberg(
        hilbert=hi, graph=lattice, sign_rule=sign_rule, J=args.J
    )
elif problem == "J1J21D":
    lattice = nk.graph.Square(N, max_neighbor_order=2)
    hi = nk.hilbert.Spin(s=1 / 2, total_sz=total_sz, N=lattice.n_nodes)
    ham = nk.operator.Heisenberg(
        hilbert=hi, graph=lattice, J=[1.0, 0.5], sign_rule=sign_rule
    )
elif problem == "J1J22D":
    L = math.isqrt(N)
    lattice = nk.graph.Square(L, max_neighbor_order=2)
    hi = nk.hilbert.Spin(s=1 / 2, total_sz=total_sz, N=lattice.n_nodes)
    ham = nk.operator.Heisenberg(
        hilbert=hi, graph=lattice, J=[1.0, 0.5], sign_rule=sign_rule
    )
elif problem == "XY1D":
    lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=total_sz)
    ham = nk.operator.XY(hilbert=hi, graph=lattice)
elif problem == "XY2D":
    L = math.isqrt(N)
    lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=total_sz)
    ham = nk.operator.XY(hilbert=hi, graph=lattice, J=-1.0)
elif problem == "CSL2D":
    L = math.isqrt(N)
    ham, hi, lattice = nk.operator.chiral_spin_liquid(L, total_sz)

print(ham)
if N <= 20:
    sp_h = ham.to_sparse()
    from scipy.sparse.linalg import eigsh

    evals, _ = eigsh(sp_h, k=2, which="SA")
    print("eigenvalues with scipy sparse:", evals)
    exact_gs_energy = evals[0]
    print(
        f"The exact ground-state energy/density are E0={exact_gs_energy} and E0/N={exact_gs_energy/N}"
    )

### Observables
from netket.operator.spin import sigmax, sigmay, sigmaz

mx_tot = sum([sigmax(hi, i) for i in range(N)])
my_tot = sum([sigmay(hi, i) for i in range(N)])
mz_tot = sum([sigmaz(hi, i) for i in range(N)])
mx_squared = mx_tot * mx_tot
my_squared = my_tot * my_tot
mz_squared = mz_tot * mz_tot
mx_tot_sign = sum([sigmax(hi, i) * (-1) ** i for i in range(N)])
my_tot_sign = sum([sigmay(hi, i) * (-1) ** i for i in range(N)])
mz_tot_sign = sum([sigmaz(hi, i) * (-1) ** i for i in range(N)])
corrxx = sum([sigmax(hi, i) * sigmax(hi, j) for (i, j) in lattice.edges()])
corryy = sum([sigmay(hi, i) * sigmay(hi, j) for (i, j) in lattice.edges()])
corrzz = sum([sigmaz(hi, i) * sigmaz(hi, j) for (i, j) in lattice.edges()])

obs = {
    "mz_tot": mz_tot,
    "mx_tot": mx_tot,
    "mx_tot_sign": mx_tot_sign,
    "mz_tot_sign": mz_tot_sign,
    "energy": ham,
}
if problem == "XY2D":
    obs = {
        "energy": ham,
        "mx_tot": mx_tot,
        "my_tot": my_tot,
        "mz_tot": mz_tot,
        "mx_tot_sign": mx_tot_sign,
        "my_tot_sign": my_tot_sign,
        "mz_tot_sign": mz_tot_sign,
        "mx_squared": mx_squared,
        "my_squared": my_squared,
        "mz_squared": mz_squared,
        "corrxx": corrxx,
        "corryy": corryy,
        "corrzz": corrzz,
    }
if problem in ["Heis1D", "Heis2D", "CSL2D"]:
    obs = {
        "energy": ham,
        "mx_tot": mx_tot,
        "my_tot": my_tot,
        "mz_tot": mz_tot,
        "mx_tot_sign": mx_tot_sign,
        "my_tot_sign": my_tot_sign,
        "mz_tot_sign": mz_tot_sign,
        "corrxx": corrxx,
        "corryy": corryy,
        "corrzz": corrzz,
    }

### Sampler

sa_diag = None
hi_hi = nk.hilbert.DoubledHilbert(hi)

if exchangeSampler and N % 2 == 0:
    print("Using Exchange sampler")
    sa_graph = nkx.rules.DoubledGraphSym(lattice)
    sa = nk.sampler.MetropolisSampler(
        hi_hi,
        nkx.rules.CustomExchangeRule(graph=sa_graph, d_max=2),
        n_chains_per_rank=n_chains_per_rank,
    )
    sa_diag = nk.sampler.MetropolisExchange(
        hi, graph=lattice, n_chains_per_rank=n_chains_per_rank, d_max=2, machine_pow=1
    )
elif customSampler:
    print("Using custom local sampler")
    if nk.utils.mpi.n_nodes * 2 >= 16:
        sa = nk.sampler.MetropolisSampler(
            hi_hi, nkx.rules.CustomLocalRule(), n_chains_per_rank=n_chains_per_rank
        )
        if twolocaldiagSampler:
            print("Using custom two local diag sampler")
            sa_diag = nk.sampler.MetropolisSampler(
                hi, nkx.rules.TwoLocalRule(), n_chains_per_rank=n_chains_per_rank, machine_pow=1
            )
        else:
            sa_diag = nk.sampler.MetropolisLocal(
                hi, n_chains_per_rank=n_chains_per_rank, machine_pow=1
            )
    else:
        sa = nk.sampler.MetropolisSampler(hi_hi, nkx.rules.CustomLocalRule(), n_chains=16)
        if twolocaldiagSampler:
            print("Using custom two local diag sampler")
            sa_diag = nk.sampler.MetropolisSampler(
                hi, nkx.rules.TwoLocalRule(), n_chains=16, machine_pow=1
            )
        else:
            sa_diag = nk.sampler.MetropolisLocal(hi, n_chains=16, machine_pow=1)
elif hamiltonianSampler:
    print("Using Hamiltonian sampler")
    ham_left = nk.operator.LocalOperator(hi_hi, ham.operators, ham.acting_on)
    ham_right = nk.operator.LocalOperator(
        hi_hi, ham.operators, [tuple(k + hi.size for k in c) for c in ham.acting_on]
    )
    hamham = ham_left - ham_right.H
    sa = nk.sampler.MetropolisHamiltonian(
        hi_hi, hamiltonian=hamham, n_chains_per_rank=n_chains_per_rank, machine_pow=2
    )
    sa_diag = nk.sampler.MetropolisHamiltonian(
        hi, ham, n_chains_per_rank=n_chains_per_rank, machine_pow=1
    )
elif exactSampler:
    print("Using exact sampler")
    sa = nk.sampler.ExactSampler(
        hi_hi, n_chains_per_rank=n_chains_per_rank, machine_pow=2
    )
    sa_diag = nk.sampler.ExactSampler(
        hi, n_chains_per_rank=n_chains_per_rank, machine_pow=1
    )
    mycb = None
else:
    # default: MetropolisLocal
    print("Using Local sampler")
    sa = nk.sampler.MetropolisLocal(hi_hi, n_chains_per_rank=n_chains_per_rank)

if hamiltonianDiagSampler:
    print("Using Hamiltonian diagsampler")
    sa_diag = nk.sampler.MetropolisHamiltonian(
        hi, ham, n_chains_per_rank=n_chains_per_rank, machine_pow=1
    )


### Variational state: EPDO
