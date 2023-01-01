import netket as nk
import netketx as nkx
import math


def get_ham(problem, N, args):

    hi = nk.hilbert.Spin(s=1 / 2, N=N)
    if problem == "niIsing1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        ham, hi = nkx.operator.quantum_ising(N, hx=args.hx, hz=args.hz, J=args.J, pbc=args.pbc)
    elif problem == "Ising1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nk.operator.Ising(hilbert=hi, graph=lattice, J=args.J, h=args.h)
    elif problem == "Ising2D":
        L = math.isqrt(N)
        lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nk.operator.Ising(hilbert=hi, graph=lattice, J=args.J, h=args.h)
    elif problem == "Heis1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nk.operator.Heisenberg(
            hilbert=hi, graph=lattice, sign_rule=args.sign_rule, J=args.J
        )
    elif problem == "Heis2D":
        L = math.isqrt(N)
        lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nk.operator.Heisenberg(
            hilbert=hi, graph=lattice, sign_rule=args.sign_rule, J=args.J
        )
    elif problem == "J1J21D":
        lattice = nk.graph.Square(N, max_neighbor_order=2)
        hi = nk.hilbert.Spin(s=1 / 2, total_sz=args.total_sz, N=lattice.n_nodes)
        ham = nk.operator.Heisenberg(
            hilbert=hi, graph=lattice, J=[1.0, 0.5], sign_rule=args.sign_rule
        )
    elif problem == "J1J22D":
        L = math.isqrt(N)
        lattice = nk.graph.Square(L, max_neighbor_order=2)
        hi = nk.hilbert.Spin(s=1 / 2, total_sz=args.total_sz, N=lattice.n_nodes)
        ham = nk.operator.Heisenberg(
            hilbert=hi, graph=lattice, J=[1.0, 0.5], sign_rule=args.sign_rule
        )
    elif problem == "XY1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nkx.operator.XY(hilbert=hi, graph=lattice)
    elif problem == "XY2D":
        L = math.isqrt(N)
        lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nkx.operator.XY(hilbert=hi, graph=lattice, J=-1.0)
    elif problem == "CSL2D":
        L = math.isqrt(N)
        ham, hi, lattice = nkx.operator.chiral_spin_liquid(L, args.total_sz)

    return ham, hi, lattice



from netket.operator.spin import sigmax, sigmay, sigmaz

def get_obs(problem, hi, lattice):
    N = lattice.n_nodes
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

    if problem == "XY2D":
        obs = {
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
    elif problem in ["Heis1D", "Heis2D", "CSL2D"]:
        obs = {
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
    else:
        obs = {
        "mz_tot": mz_tot,
        "mx_tot": mx_tot,
        "mx_tot_sign": mx_tot_sign,
        "mz_tot_sign": mz_tot_sign,
    }
    return obs

def get_sampler(hi, hi_hi, lattice, args, ham=None):
    sa_diag = None
    
    if args.exchangeSampler and N % 2 == 0:
        print("Using Exchange sampler")
        sa_graph = nkx.sampler.rules.DoubledGraphSym(lattice)
        sa = nk.sampler.MetropolisSampler(
            hi_hi,
            nkx.sampler.rules.CustomExchangeRule(graph=sa_graph, d_max=2),
            n_chains_per_rank=n_chains_per_rank,
        )
        sa_diag = nk.sampler.MetropolisExchange(
            hi, graph=lattice, n_chains_per_rank=n_chains_per_rank, d_max=2, machine_pow=1
        )
    elif args.customSampler:
        print("Using custom local sampler")
        if nk.utils.mpi.n_nodes * 2 >= 16:
            sa = nk.sampler.MetropolisSampler(
                hi_hi, nkx.sampler.rules.CustomLocalRule(), n_chains_per_rank=n_chains_per_rank
            )
            if args.twolocaldiagSampler:
                print("Using custom two local diag sampler")
                sa_diag = nk.sampler.MetropolisSampler(
                    hi, nkx.sampler.rules.TwoLocalRule(), n_chains_per_rank=n_chains_per_rank, machine_pow=1
                )
            else:
                sa_diag = nk.sampler.MetropolisLocal(
                    hi, n_chains_per_rank=n_chains_per_rank, machine_pow=1
                )
        else:
            sa = nk.sampler.MetropolisSampler(hi_hi, nkx.sampler.rules.CustomLocalRule(), n_chains=16)
            if args.twolocaldiagSampler:
                print("Using custom two local diag sampler")
                sa_diag = nk.sampler.MetropolisSampler(
                    hi, nkx.sampler.rules.TwoLocalRule(), n_chains=16, machine_pow=1
                )
            else:
                sa_diag = nk.sampler.MetropolisLocal(hi, n_chains=16, machine_pow=1)
    elif args.hamiltonianSampler:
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
    elif args.exactSampler:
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

    if args.hamiltonianDiagSampler:
        print("Using Hamiltonian diagsampler")
        sa_diag = nk.sampler.MetropolisHamiltonian(
            hi, ham, n_chains_per_rank=n_chains_per_rank, machine_pow=1
        )
    return sa, sa_diag

import optax
def get_optimizer(lr, args):
    op = optax.sgd(lr)
    preconditioner = None,
    return op, preconditioner


def get_filename(args):

    filename = f"{problem}pbc{pbc}sign{sign_rule}sz{total_sz}N{N}_{task}{multiplier}_{method}width{width}strides{strides}dilation{dilation}krausdim{kraus_dim}sym{sym}_niters{n_iters}_lr{lr}scheduler{use_scheduler}_sr{preconditioner}diagshift{diag_shift}_sgd{sgd}_ns{n_samples}_nsd{n_samples_diag}_nchains{n_chains}_samplerCustom{customSampler}Ham{hamiltonianSampler}Ex{exchangeSampler}"
    return filename