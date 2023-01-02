import netket as nk
import netketx as nkx
import math


def get_ham(args):
    N = args.N
    problem = args.problem
    hi = nk.hilbert.Spin(s=1 / 2, N=N)
    if problem == "niIsing1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        ham, hi = nkx.operator.quantum_ising(
            N, hx=args.hx, hz=args.hz, J=args.J, pbc=args.pbc
        )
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
        ham = nkx.operator.XY(
            hilbert=hi, graph=lattice, J=args.J
        )  # more interesting for -1.0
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

    if problem == ["XY1D", "XY2D"]:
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
    elif problem in ["Heis1D", "Heis2D", "CSL2D", "J1J22D", "J1J21D"]:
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
            "corrxx": corrxx,
            "corrzz": corrzz,
        }
    return obs


def get_sampler_mixed(hi, hi_hi, lattice, args, ham=None):
    # TODO: add GPU sampler support by setting n_chains_per_rank to proper value

    sa_diag = None
    N = lattice.n_nodes
    if args.exchange_sampler and N % 2 == 0:
        print("Using Exchange sampler")
        sa_graph = nkx.sampler.rules.DoubledGraphSym(lattice)
        sa = nk.sampler.MetropolisSampler(
            hi_hi,
            nkx.sampler.rules.CustomExchangeRule(graph=sa_graph, d_max=2),
            n_chains_per_rank=args.n_chains_per_rank,
        )
        sa_diag = nk.sampler.MetropolisExchange(
            hi,
            graph=lattice,
            n_chains_per_rank=args.n_chains_per_rank,
            d_max=2,
            machine_pow=1,
        )
    elif args.custom_sampler:
        print("Using customized local sampler")
        if nk.utils.mpi.n_nodes * 2 >= 16:
            sa = nk.sampler.MetropolisSampler(
                hi_hi,
                nkx.sampler.rules.CustomLocalRule(),
                n_chains_per_rank=args.n_chains_per_rank,
            )
            if args.twolocal_diagsampler:
                print("Using customized two local diag sampler")
                sa_diag = nk.sampler.MetropolisSampler(
                    hi,
                    nkx.sampler.rules.TwoLocalRule(),
                    n_chains_per_rank=args.n_chains_per_rank,
                    machine_pow=1,
                )
            else:
                sa_diag = nk.sampler.MetropolisLocal(
                    hi, n_chains_per_rank=args.n_chains_per_rank, machine_pow=1
                )
        else:
            sa = nk.sampler.MetropolisSampler(
                hi_hi, nkx.sampler.rules.CustomLocalRule(), n_chains=16
            )
            if args.twolocal_diagsampler:
                print("Using custom two local diag sampler")
                sa_diag = nk.sampler.MetropolisSampler(
                    hi,
                    nkx.sampler.rules.TwoLocalRule(),
                    n_chains_per_rank=args.n_chains_per_rank,
                    machine_pow=1,
                )
            else:
                sa_diag = nk.sampler.MetropolisLocal(
                    hi, n_chains_per_rank=args.n_chains_per_rank, machine_pow=1
                )
    elif args.ham_sampler:
        print("Using Hamiltonian sampler")
        ham_left = nk.operator.LocalOperator(hi_hi, ham.operators, ham.acting_on)
        ham_right = nk.operator.LocalOperator(
            hi_hi, ham.operators, [tuple(k + hi.size for k in c) for c in ham.acting_on]
        )
        hamham = ham_left - ham_right.H
        sa = nk.sampler.MetropolisHamiltonian(
            hi_hi,
            hamiltonian=hamham,
            n_chains_per_rank=args.n_chains_per_rank,
            machine_pow=2,
        )
        sa_diag = nk.sampler.MetropolisHamiltonian(
            hi, ham, n_chains_per_rank=args.n_chains_per_rank, machine_pow=1
        )
    elif args.exact_sampler:
        print("Using exact sampler")
        sa = nk.sampler.ExactSampler(
            hi_hi, n_chains_per_rank=args.n_chains_per_rank, machine_pow=2
        )
        sa_diag = nk.sampler.ExactSampler(
            hi, n_chains_per_rank=args.n_chains_per_rank, machine_pow=1
        )
    else:
        # default: MetropolisLocal
        print("Using Local sampler")
        sa = nk.sampler.MetropolisLocal(hi_hi, n_chains_per_rank=args.n_chains_per_rank)

    if args.ham_diagsampler:
        print("Using Hamiltonian diagsampler")
        sa_diag = nk.sampler.MetropolisHamiltonian(
            hi, ham, n_chains_per_rank=args.n_chains_per_rank, machine_pow=1
        )
    return sa, sa_diag


import optax


def get_optimizer(args):
    lr_schedule = args.lr

    if args.preconditioner:
        print("Using SGD + Stochastic Reconfiguration")
        op = optax.sgd(lr_schedule)
        # if noisy:
        #     op = optax.noisy_sgd(lr_schedule, eta=0.001)
        preconditioner = nk.optimizer.SR(diag_shift=args.diag_shift)
        # preconditioner = nk.optimizer.SR(solver=nk.optimizer.solver.cholesky)
    else:
        print("Using Adam")
        op = optax.adam(lr_schedule)
        preconditioner = None

    if args.sgd:
        print("Using SGD")
        op = optax.sgd(lr_schedule)
        preconditioner = None

    return op, preconditioner


def get_model_mixed(hi, args):
    if args.model == "EPDO":
        kernel_size = (args.width,)
        strides_size = (args.strides,)
        dilation_size = (args.dilation,)
        if "2D" in args.problem:
            kernel_size = (args.width, args.width)
            strides_size = (args.strides, args.strides)
            dilation_size = (args.dilation, args.dilation)
        ma = nkx.models.EPDO(
            hilbert=hi,
            kernel_size=kernel_size,
            strides=strides_size,
            input_dilation=dilation_size,
            kernel_dilation=dilation_size,
            kraus_dim=args.kraus_dim,
            param_dtype=args.dtype,
        )
    elif args.model == "NDM":
        ma = nk.models.NDM(
            alpha=args.alpha_ndm,
            beta=args.beta_ndm,
            use_visible_bias=args.use_visible_bias,
            use_hidden_bias=args.use_hidden_bias,
            use_ancilla_bias=args.use_ancilla_bias,
            # param_dtype=args.dtype
        )
    elif args.model == "MPDO":
        if args.pbc:
            ma = nkx.models.MPDOPeriodic(
                hilbert=hi,
                bond_dim=args.bond_dim_mpdo,
                kraus_dim=args.kraus_dim,
                param_dtype=args.dtype,
            )
        else:
            ma = nkx.models.MPDOOpen_triangle(
                hilbert=hi,
                bond_dim=args.bond_dim_mpdo,
                kraus_dim=args.kraus_dim,
                param_dtype=args.dtype,
            )
    elif args.model == "SBDODiagonal":
        ma = nkx.models.SBDODiagonal(
            hilbert=hi,
            num_strings=args.num_strings_sbdo_diag,
            bond_dim=args.bond_dim_sbdo_diag,
            kraus_dim=args.kraus_dim,
            param_dtype=args.dtype,
        )
    # elif args.model == "SBDO":
    return ma


def get_filename_mixed(args):
    filename = "test"
    # if args.beta_mode:
    #     args.task = "BETA"
    #     filename = f"{args.problem}pbc{args.pbc}sign{args.sign_rule}sz{args.total_sz}N{args.N}_{args.task}{args.multiplier}_{args.model}width{args.width}strides{args.strides}dilation{args.dilation}krausdim{args.kraus_dim}sym{args.sym}_niters{args.n_iters}_lr{args.lr}_sr{args.preconditioner}diagshift{args.diag_shift}_sgd{args.sgd}_ns{args.n_samples}_nsd{args.n_samples_diag}_nchains{args.n_chains}_samplerCustom{args.custom_sampler}Ham{args.ham_sampler}Ex{args.exchange_sampler}"
    # elif args.lamda_mode:
    #     args.task = "LAMDA"
    #     filename = f"{args.problem}pbc{args.pbc}sign{args.sign_rule}sz{args.total_sz}N{args.N}_{args.task}{args.multiplier}_{args.model}width{args.width}strides{args.strides}dilation{args.dilation}krausdim{args.kraus_dim}sym{args.sym}_niters{args.n_iters}_lr{args.lr}_sr{args.preconditioner}diagshift{args.diag_shift}_sgd{args.sgd}_ns{args.n_samples}_nsd{args.n_samples_diag}_nchains{args.n_chains}_samplerCustom{args.custom_sampler}Ham{args.ham_sampler}Ex{args.exchange_sampler}"

    return filename
