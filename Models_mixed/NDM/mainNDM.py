# Import
import os, json, time

os.environ["JAX_PLATFORM_NAME"] = "cpu"

import numpy as np
import math

import jax
from jax import tree_map
from jax import numpy as jnp
from functools import partial

import netket as nk
from netket.operator.spin import sigmax, sigmaz, sigmay
from netket import jax as nkjax

from exact_functions import entropy_exact_vstate
from mc_free_energy_grad import free_energy_and_grad
from mc_finite_energy_grad import finite_energy_and_grad
from vmc_mixed import VMC_Mixed
from mc_entropy import entropy_sample
from callbacks import mycb
import flax
import netket.nn as nknn

print(
    f"mpi.n_nodes={nk.utils.mpi.n_nodes}, mpi.rank={nk.utils.mpi.rank}",
)

### Parameters
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--n", required=False, type=int, default=10, dest="N", help="system size"
)
parser.add_argument(
    "--alpha", required=False, type=float, default=1.0, dest="alpha", help="alpha"
)
parser.add_argument(
    "--beta", required=False, type=float, default=1.0, dest="beta", help="beta"
)
parser.add_argument(
    "--var", required=False, type=float, default=-1, dest="var", help="var"
)
parser.add_argument(
    "--problem",
    required=False,
    type=str,
    default="niIsing",
    dest="problem",
    help="problem Hamiltonian: Ising, niIsing",
)
parser.add_argument(
    "--nsamples",
    required=False,
    type=int,
    default=40000,
    dest="n_samples",
    help="number of samples",
)
parser.add_argument(
    "--nsamplesdiag",
    required=False,
    type=int,
    default=10000,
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
    "--lr", required=False, type=float, default=0.03, dest="lr", help="learning rate"
)
parser.add_argument(
    "--scheduler",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="scheduler",
    help="use scheduler for adjusting learning rate",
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
    "--real",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=True,
    dest="real",
    help="real or complex parameters",
)
parser.add_argument(
    "--sym",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="sym",
    help="symmetric NDM",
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
    "--exact_mode",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="exact_mode",
    help="Exact mode",
)
parser.add_argument(
    "--twolocaldiag_sampler",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="twolocaldiag",
    help="Using two local diagnoal sampler",
)
parser.add_argument(
    "--start_from_identity",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="start_from_identity",
    help="start from identity matrix",
)
parser.add_argument(
    "--pbc",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="pbc",
    help="pbc(true) or apc(false)",
)
parser.add_argument(
    "--vb",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=True,
    dest="use_visible_bias",
    help="use visible bias (true) or not (false)",
)
parser.add_argument(
    "--hb",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="use_hidden_bias",
    help="use hidden bias (true) or not (false)",
)
parser.add_argument(
    "--ab",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="use_ancilla_bias",
    help="use ancilla bias (true) or not (false)",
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
    "--cholesky)",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="cholesky",
    help="SR: cholesky)",
)
parser.add_argument(
    "--diagshift",
    required=False,
    type=float,
    default=0.01,
    dest="diag_shift",
    help="diag_shift in the stochastic reconfiguration",
)
parser.add_argument(
    "--monitorentropy",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="monitor_entropy",
    help="monitor_entropy",
)
parser.add_argument(
    "--filename",
    required=False,
    type=str,
    default=None,
    dest="filename_loadfrom",
    help="load from file",
)

parser.add_argument(
    "--change_to_sr",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="change_to_sr",
    help="change to stochastif reconfiguration",
)
parser.add_argument(
    "--decrease_lr",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="decrease_lr",
    help="change to stochastif reconfiguration",
)
parser.add_argument(
    "--noisy",
    required=False,
    type=lambda x: (str(x).lower() == "true"),
    default=False,
    dest="noisy",
    help="noisy?",
)

### Hams
parser.add_argument(
    "--h",
    required=False,
    type=float,
    default=1,
    dest="h",
    help="h of the transverse field Ising model",
)
parser.add_argument(
    "--J", required=False, type=float, default=1, dest="J", help="J of Ising model"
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

#### for beta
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

#### for lambda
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

args = parser.parse_args()
print(args)

problem = args.problem
method = "NDM"
N = args.N
alpha = args.alpha
beta = args.beta
var = args.var
sym = args.sym
n_samples = args.n_samples
n_samples_diag = args.n_samples_diag
lr = args.lr
n_iters = args.n_iters

n_chains = args.n_chains
n_chains_per_rank = n_chains // nk.utils.mpi.n_nodes

preconditioner = args.sr
change_to_sr = args.change_to_sr
decrease_lr = args.decrease_lr
sgd = args.sgd
noisy = args.noisy
cholesky = args.cholesky
diag_shift = args.diag_shift

total_sz = args.totalsz
use_scheduler = args.scheduler
pbc = args.pbc
use_visible_bias = args.use_visible_bias
use_hidden_bias = args.use_hidden_bias
use_ancilla_bias = args.use_ancilla_bias
sign_rule = args.signrule
customSampler = args.custom
hamiltonianSampler = args.hamiltonian
hamiltonianDiagSampler = args.hamiltoniandiag
exchangeSampler = args.exchange
exactSampler = args.exact
exactMode = args.exact_mode
twolocaldiagSampler = args.twolocaldiag

start_from_identity = args.start_from_identity


#### for beta
monitor_entropy = args.monitor_entropy
monitor_free_energy = args.monitor_free_energy
if args.hundredbeta > 0:
    invT = args.hundredbeta / 100.0
else:
    invT = args.tenbeta / 10.0

#### for lamda
if args.ten_energy_density >= 0:
    E_density = -args.ten_energy_density / 10.0
    E = -args.ten_energy_density / 10.0 * N
else:
    E_density = -args.energy / N
    E = -args.energy

lamda = args.lamda
monitor_finite_energy = args.monitor_finite_energy


if lamda == 1001:
    print("beta mode")
    task = "invT"
    multiplier = invT
else:
    print("lamda mode")
    task = "lamda"
    multiplier = lamda


### Ham
hi = nk.hilbert.Spin(s=1 / 2, N=N)
if problem == "niIsing":
    lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=pbc)
    from hamiltonians import quantum_ising

    ham, hi = quantum_ising(N, hx=args.hx, hz=args.hz, J=args.J, pbc=pbc)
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
    from hamiltonians import XY

    lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=total_sz)
    ham = XY(hilbert=hi, graph=lattice)
elif problem == "XY2D":
    from hamiltonians import XY

    L = math.isqrt(N)
    lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=pbc)
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=total_sz)
    ham = XY(hilbert=hi, graph=lattice, J=-1.0)
elif problem == "CSL2D":
    from hamiltonians import chiral_spin_liquid

    L = math.isqrt(N)
    ham, hi, lattice = chiral_spin_liquid(L, total_sz)

print(ham)

if N <= 20:
    evals = nk.exact.lanczos_ed(ham, compute_eigenvectors=False)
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

if problem in ["Heis2D", "J1J22D"]:
    structure_factor = nk.operator.LocalOperator(hi)
    for i in range(0, L):
        for j in range(0, L):
            structure_factor += (sigmaz(hi, i) * sigmaz(hi, j)) * ((-1) ** (i - j)) / L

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
    from metropolis_rules import CustomExchangeRule, DoubledGraphSym

    print("Using Exchange sampler")
    sa_graph = DoubledGraphSym(lattice)
    sa = nk.sampler.MetropolisSampler(
        hi_hi,
        CustomExchangeRule(graph=sa_graph, d_max=2),
        n_chains_per_rank=n_chains_per_rank,
    )
    sa_diag = nk.sampler.MetropolisExchange(
        hi, graph=lattice, n_chains_per_rank=n_chains_per_rank, d_max=2, machine_pow=1
    )
elif customSampler:
    print("Using custom local sampler")
    from metropolis_rules import CustomLocalRule

    if nk.utils.mpi.n_nodes * 2 >= 16:
        sa = nk.sampler.MetropolisSampler(
            hi_hi, CustomLocalRule(), n_chains_per_rank=n_chains_per_rank
        )
        if twolocaldiagSampler:
            print("Using custom two local diag sampler")
            from metropolis_rules import TwoLocalRule

            sa_diag = nk.sampler.MetropolisSampler(
                hi, TwoLocalRule(), n_chains_per_rank=n_chains_per_rank, machine_pow=1
            )
        else:
            sa_diag = nk.sampler.MetropolisLocal(
                hi, n_chains_per_rank=n_chains_per_rank, machine_pow=1
            )
    else:
        sa = nk.sampler.MetropolisSampler(hi_hi, CustomLocalRule(), n_chains=16)
        if twolocaldiagSampler:
            print("Using custom two local diag sampler")
            from metropolis_rules import TwoLocalRule

            sa_diag = nk.sampler.MetropolisSampler(
                hi, TwoLocalRule(), n_chains=16, machine_pow=1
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

## RBM model

if start_from_identity == False:
    kernel_init = jax.nn.initializers.normal(stddev=2 / (alpha + beta) / N / N)
    hidden_bias_init = jax.nn.initializers.normal(stddev=0.05 / (alpha + beta) / N)
    visible_bias_init = jax.nn.initializers.normal(stddev=0.05 / (alpha + beta) / N)
    # kernel_init = jax.nn.initializers.normal(stddev=0.1)
elif start_from_identity:
    kernel_init = jax.nn.initializers.normal(stddev=0.1)
    hidden_bias_init = jax.nn.initializers.normal(stddev=0.1)
    visible_bias_init = jax.nn.initializers.normal(stddev=0.1)

if args.sym:
    print("Using real symmetric NDM")
    from ndmSym import NDMSym

    # print(lattice.translation_group())
    # print(lattice.automorphisms())
    # 1D
    if problem in ["niIsing", "Ising", "Heis1D", "J1J21D", "XY1D"]:
        symmetries = lattice.translation_group()
    # 2D
    else:
        symmetries = lattice.automorphisms()
    print("The number of symmetries is ", len(symmetries))
    ma = NDMSym(
        symmetries=symmetries,
        alpha=alpha,
        beta=beta,
        use_visible_bias=use_visible_bias,
        use_hidden_bias=use_hidden_bias,
        use_ancilla_bias=use_ancilla_bias,
        kernel_init=kernel_init,
        bias_init=hidden_bias_init,
        visible_bias_init=visible_bias_init,
    )
elif args.real:
    print("Using real NDM")
    ma = nk.models.NDM(
        alpha=alpha,
        beta=beta,
        use_visible_bias=use_visible_bias,
        use_hidden_bias=use_hidden_bias,
        use_ancilla_bias=use_ancilla_bias,
        kernel_init=kernel_init,
        bias_init=hidden_bias_init,
        visible_bias_init=visible_bias_init,
    )
else:
    print("Using complex NDM")
    from ndm_complex_activ import complexNDM

    # ma = complexNDM(alpha=alpha, beta=beta, param_dtype=np.complex128, use_visible_bias=use_visible_bias, use_hidden_bias=use_hidden_bias, use_ancilla_bias=use_ancilla_bias, kernel_init=kernel_init, bias_init=hidden_bias_init, visible_bias_init=visible_bias_init)
    # ma = complexNDM(alpha=alpha, beta=beta, param_dtype=np.complex128, use_visible_bias=use_visible_bias, use_hidden_bias=use_hidden_bias, use_ancilla_bias=use_ancilla_bias, kernel_init=kernel_init, bias_init=hidden_bias_init, visible_bias_init=visible_bias_init, activation=nknn.reim_selu) # not working
    ma = complexNDM(
        alpha=alpha,
        beta=beta,
        param_dtype=np.complex128,
        use_visible_bias=use_visible_bias,
        use_hidden_bias=use_hidden_bias,
        use_ancilla_bias=use_ancilla_bias,
        kernel_init=kernel_init,
        bias_init=hidden_bias_init,
        visible_bias_init=visible_bias_init,
        activation=nknn.softplus,
    )

# Variational state
vs = nk.vqs.MCMixedState(
    sa, ma, n_samples=n_samples, n_samples_diag=n_samples_diag, sampler_diag=sa_diag
)

# vs.init_parameters(jax.nn.initializers.normal(stddev=2/(alpha+beta)/N/N))
if var > 0:
    vs.init_parameters(jax.nn.initializers.normal(stddev=var))
print(f"\n### RBM calculation has {vs.n_parameters} parameters")

if start_from_identity:
    # import flax
    pars = flax.core.unfreeze(vs.parameters)
    if args.real:
        if args.sym == False:
            print(type(pars["Mixed"]["Symm"]["kernel"]))
            pars["Mixed"]["Symm"]["kernel"] = (
                pars["Mixed"]["Symm"]["kernel"]
                .at[0:N, 0:N]
                .set(jnp.pi * jnp.eye(N) / 2)
            )
            pars["Mixed"]["ASymm"]["kernel"] = (
                pars["Mixed"]["ASymm"]["kernel"]
                .at[0:N, 0:N]
                .set(jnp.pi * jnp.eye(N) / 2)
            )
            vs.parameters = pars
        elif args.sym == True:
            pars["Mixed"]["Symm"]["kernel"] = (
                pars["Mixed"]["Symm"]["kernel"].at[0, 0, 0].set(jnp.pi / 2)
            )
            pars["Mixed"]["ASymm"]["kernel"] = (
                pars["Mixed"]["ASymm"]["kernel"].at[0, 0, 0].set(jnp.pi / 2)
            )
    elif args.real == False:
        pars["Mixed"]["Dense"]["kernel"] = (
            pars["Mixed"]["Dense"]["kernel"]
            .at[0:N, 0:N]
            .set(1j * jnp.pi / 4 * jnp.eye(N))
        )
        # pars['hidden']['visible_bias'] = jnp.zeros([N])
        # pars['hidden']["Dense"]['kernel'] = jnp.zeros([N,N])
    vs.parameters = pars

if args.filename_loadfrom is not None:
    import flax

    with open(f"{args.filename_loadfrom}.mpack", "rb") as file:
        vs.variables = flax.serialization.from_bytes(vs.variables, file.read())


if lamda == 1001:
    # beta mode
    filename = f"{problem}pbc{pbc}sign{sign_rule}sz{total_sz}N{N}_{task}{multiplier}_{method}alpha{alpha}beta{beta}sym{sym}real{args.real}_niters{n_iters}_lr{lr}scheduler{use_scheduler}_sr{preconditioner}diagshift{diag_shift}_sgd{sgd}_ns{n_samples}_nsd{n_samples_diag}_nchains{n_chains}_samplerCustom{customSampler}Ham{hamiltonianSampler}Ex{exchangeSampler}_vb{use_visible_bias}_hb{use_hidden_bias}_ab{use_ancilla_bias}_identity{start_from_identity}"
else:
    # lamda mode
    filename = f"{problem}pbc{pbc}sign{sign_rule}sz{total_sz}N{N}_{task}{multiplier}_Edensity{E_density}_{method}_alpha{alpha}beta{beta}sym{sym}real{args.real}_niters{n_iters}_lr{lr}scheduler{use_scheduler}_sr{preconditioner}diagshift{diag_shift}_sgd{sgd}_ns{n_samples}_nsd{n_samples_diag}_nchains{n_chains}_samplerCustom{customSampler}Ham{hamiltonianSampler}Ex{exchangeSampler}_vb{use_visible_bias}_hb{use_hidden_bias}_ab{use_ancilla_bias}_identity{start_from_identity}"

print(f"The filename is {filename}")
fullfilename = "Data/" + filename + ".mpack"
import os.path

if os.path.exists(fullfilename):
    print(f"File exists already as {fullfilename}")
    print("continuing optimization")
    import flax

    with open(f"{fullfilename}", "rb") as file:
        # only load model parameters
        # vs = flax.serialization.from_bytes(vs, file.read())
        # load variational state parameters
        vs.variables = flax.serialization.from_bytes(vs.variables, file.read())

    n_iters = n_iters + 1
    if change_to_sr:
        print("changed to sr")
        preconditioner = True
    if decrease_lr:
        # print("lr decreased to 0.003")
        # lr = 0.003;
        print("lr decreased to 0.001")
        lr = 0.001
        diag_shift = 0.001


# Gradients

if exactMode:
    from exact_grads import expect_and_grad, entropy_grad, free_energy_and_grad

    print("Using exact mode")

### Gradient
print(f"\n### Testings gradients")
for i in range(2):
    start = time.time()
    if lamda == 1001:
        energy, free_energy_grad = free_energy_and_grad(vs, ham, multiplier)
    else:
        energy, free_energy_grad = finite_energy_and_grad(vs, ham, E, multiplier)
    end = time.time()
    print("The gradient calculation took", end - start, "seconds")

### Optimization

import optax

if use_scheduler:
    # modulus_schedule = optax.linear_schedule(lr,lr*0.01,n_iters)
    modulus_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.001,
        peak_value=lr,
        warmup_steps=20,
        decay_steps=n_iters // 2,
        end_value=0.001,
    )
    lr_schedule = modulus_schedule
else:
    lr_schedule = lr

if preconditioner:
    print("Using SGD + Stochastic Reconfiguration")
    op = optax.sgd(lr_schedule)
    if noisy:
        op = optax.noisy_sgd(lr_schedule, eta=0.001)
    sr = nk.optimizer.SR(diag_shift=diag_shift)
    # sr = nk.optimizer.SR(solver=nk.optimizer.solver.cholesky)
else:
    print("Using Adam")
    op = optax.adam(lr_schedule)
    # op = nk.optimizer.RmsProp(lr)
    sr = None

if sgd:
    print("Using SGD")
    op = optax.sgd(lr_schedule)
    sr = None

if cholesky:
    print("Using cholesky")
    sr = nk.optimizer.SR(solver=nk.optimizer.solver.cholesky)

if lamda == 1001:
    # beta mode
    gs = VMC_Mixed(
        ham,
        op,
        free_energy_and_grad,
        variational_state=vs,
        invT=multiplier,
        monitor_entropy=monitor_entropy,
        monitor_free_energy=monitor_free_energy,
        preconditioner=sr,
    )
    filename = f"{problem}pbc{pbc}sign{sign_rule}sz{total_sz}N{N}_{task}{multiplier}_{method}alpha{alpha}beta{beta}sym{sym}real{args.real}_niters{n_iters}_lr{lr}scheduler{use_scheduler}_sr{preconditioner}diagshift{diag_shift}_sgd{sgd}_ns{n_samples}_nsd{n_samples_diag}_nchains{n_chains}_samplerCustom{customSampler}Ham{hamiltonianSampler}Ex{exchangeSampler}_vb{use_visible_bias}_hb{use_hidden_bias}_ab{use_ancilla_bias}_identity{start_from_identity}"
else:
    # lamda mode
    gs = VMC_Mixed(
        ham,
        op,
        finite_energy_and_grad,
        variational_state=vs,
        invT=None,
        lamda=multiplier,
        E=E,
        monitor_entropy=monitor_entropy,
        monitor_finite_energy=monitor_finite_energy,
        preconditioner=sr,
    )
    filename = f"{problem}pbc{pbc}sign{sign_rule}sz{total_sz}N{N}_{task}{multiplier}_Edensity{E_density}_{method}_alpha{alpha}beta{beta}sym{sym}real{args.real}_niters{n_iters}_lr{lr}scheduler{use_scheduler}_sr{preconditioner}diagshift{diag_shift}_sgd{sgd}_ns{n_samples}_nsd{n_samples_diag}_nchains{n_chains}_samplerCustom{customSampler}Ham{hamiltonianSampler}Ex{exchangeSampler}_vb{use_visible_bias}_hb{use_hidden_bias}_ab{use_ancilla_bias}_identity{start_from_identity}"
print(filename)


print("\n### Before the optimization")
entropy, purity = entropy_sample(vs)
energy = vs.expect(ham).mean
print(f"entropy={entropy}, purity={purity}")
print(f"energy={energy}")
if lamda == 1001:
    # beta mode
    print(f"free_energy F={multiplier*energy-entropy.mean}")
else:
    # lamda mode
    print(f"J={-entropy.mean+(multiplier**2)*(E-energy)**2/2}")


print("\n### Optimization started")


start = time.time()
if exactSampler:
    gs.run(n_iters, out="Data/" + filename, obs=obs)
else:
    gs.run(n_iters, out="Data/" + filename, obs=obs, callback=mycb)
end = time.time()
print("The RBM calculation took", end - start, "seconds")


print("\n### After the optimization")
entropy, purity = entropy_sample(vs)
energy = vs.expect(ham).mean
print(f"With vs.n_samples={vs.n_samples} and vs.n_samples_diag={vs.n_samples_diag}")
print(f"entropy={entropy}, purity={purity}")
print(f"energy={energy}")
if lamda == 1001:
    print(f"free_energy F={multiplier*energy-entropy.mean}")
else:
    print(f"finite energy J={-entropy.mean+(multiplier**2)*(E-energy)**2/2}")


### Data
data = json.load(open("Data/" + filename + ".log"))
iters_NDM = np.array(data["energy"]["iters"])
energy_NDM = np.array(data["energy"]["Mean"]["real"])
mz_tot_NDM = np.array(data["mz_tot"]["Mean"]["real"])
mx_tot_NDM = np.array(data["mx_tot"]["Mean"]["real"])

if monitor_entropy and lamda != 1001:
    print("Plotting finite energy J(rho)")
    entropy_NDM = np.array(
        [np.Inf if v is None else v for v in data["Entropy"]["value"]]
    )
    finite_energy_NDM = -entropy_NDM + (multiplier**2) / 2 * (energy_NDM - E) ** 2
    for k in range(5):
        ind = np.argsort(finite_energy_NDM)[k]
        print(
            f"{k}: J(rho)={finite_energy_NDM[ind]}, mz_tot={mz_tot_NDM[ind]}, mx_tot={mx_tot_NDM[ind]}"
        )

if monitor_free_energy and lamda == 1001:
    ## beta mode
    print("Plotting free energy F(rho)")
    free_energy_NDM = np.array(
        [np.Inf if v is None else v for v in data["FreeEnergy"]["value"]]
    )
    for k in range(5):
        ind = np.argsort(free_energy_NDM)[k]
        print(
            f"{k}: F(rho)={free_energy_NDM[ind]}, mz_tot={mz_tot_NDM[ind]}, mx_tot={mx_tot_NDM[ind]}"
        )
