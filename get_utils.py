import netket as nk
import netketx as nkx
import math
import numpy as np


def get_ham(args):
    N = args.N
    problem = args.problem
    hi = nk.hilbert.Spin(s=1 / 2, N=N)

    if problem == "niIsing1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        ham, hi = nkx.operator.quantum_ising(N, hx=args.hx, hz=args.hz, J=args.J, pbc=args.pbc)
        ham_name = f"{args.problem}pbc{args.pbc}J{args.J}hx{args.hx}hz{args.hz}N{args.N}"
    elif problem == "Ising1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nk.operator.Ising(hilbert=hi, graph=lattice, J=args.J, h=args.h)
        ham_name = f"{args.problem}pbc{args.pbc}J{args.J}h{args.h}N{args.N}"
    elif problem == "Ising2D":
        L = math.isqrt(N)
        lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nk.operator.Ising(hilbert=hi, graph=lattice, J=args.J, h=args.h)
        ham_name = f"{args.problem}pbc{args.pbc}J{args.J}h{args.h}N{args.N}"
    elif problem == "Heis1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nk.operator.Heisenberg(hilbert=hi, graph=lattice, sign_rule=args.sign_rule, J=args.J)
        ham_name = f"{args.problem}pbc{args.pbc}sign{args.sign_rule}totsz{args.total_sz}J{args.J}N{args.N}"
    elif problem == "Heis2D":
        L = math.isqrt(N)
        lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nk.operator.Heisenberg(hilbert=hi, graph=lattice, sign_rule=args.sign_rule, J=args.J)
        ham_name = f"{args.problem}pbc{args.pbc}sign{args.sign_rule}totsz{args.total_sz}J{args.J}N{args.N}"
    elif problem == "J1J21D":
        lattice = nk.graph.Square(N, max_neighbor_order=2)
        hi = nk.hilbert.Spin(s=1 / 2, total_sz=args.total_sz, N=lattice.n_nodes)
        ham = nk.operator.Heisenberg(hilbert=hi, graph=lattice, J=[args.J1, args.J2], sign_rule=args.sign_rule)
        ham_name = f"{args.problem}pbc{args.pbc}totsz{args.total_sz}J1{args.J1}J2{args.J2}N{args.N}"
    elif problem == "J1J22D":
        L = math.isqrt(N)
        lattice = nk.graph.Square(L, max_neighbor_order=2)
        hi = nk.hilbert.Spin(s=1 / 2, total_sz=args.total_sz, N=lattice.n_nodes)
        ham = nk.operator.Heisenberg(hilbert=hi, graph=lattice, J=[args.J1, args.J2], sign_rule=args.sign_rule)
        ham_name = f"{args.problem}pbc{args.pbc}totsz{args.total_sz}J1{args.J1}J2{args.J2}N{args.N}"
    elif problem == "XY1D":
        lattice = nk.graph.Hypercube(length=N, n_dim=1, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nkx.operator.XY(hilbert=hi, graph=lattice)
        ham_name = f"{args.problem}pbc{args.pbc}totsz{args.total_sz}J{args.J}N{args.N}"
    elif problem == "XY2D":
        L = math.isqrt(N)
        lattice = nk.graph.Hypercube(length=L, n_dim=2, pbc=args.pbc)
        hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=args.total_sz)
        ham = nkx.operator.XY(hilbert=hi, graph=lattice, J=args.J)  # more interesting for -1.0
        ham_name = f"{args.problem}pbc{args.pbc}totsz{args.total_sz}J{args.J}N{args.N}"
    elif problem == "CSL2D":
        L = math.isqrt(N)
        ham, hi, lattice = nkx.operator.chiral_spin_liquid(L, args.total_sz)
        ham_name = f"{args.problem}pbc{args.pbc}totsz{args.total_sz}J{1.0}Jc{1.0}N{args.N}"

    return ham, hi, lattice, ham_name


from netket.operator.spin import sigmax, sigmay, sigmaz


def get_obs(problem, ham, hi, lattice, obs_fast=False):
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

    obs_common = {
        "mx_tot": mx_tot,
        "my_tot": my_tot,
        "mz_tot": mz_tot,
        "mx_tot_sign": mx_tot_sign,
        "my_tot_sign": my_tot_sign,
        "mz_tot_sign": mz_tot_sign,
        "corrxx": corrxx,
        "corryy": corryy,
        "corrzz": corrzz,
        "Energy": ham,
    }
    if problem in ["XY1D", "XY2D"]:
        obs = obs_common.copy()
        obs.update(
            {
                "mx_squared": mx_squared,
                "my_squared": my_squared,
                "mz_squared": mz_squared,
            }
        )
    elif problem in ["Heis1D", "Heis2D", "CSL2D", "J1J22D", "J1J21D"]:
        obs = obs_common
    elif problem in ["Ising1D", "niIsing1D", "Ising2D"]:
        obs = obs_common.copy()
        obs.pop("my_tot")
        obs.pop("my_tot_sign")
        obs.pop("corryy")
    else:
        obs = {"Energy": ham}
    if obs_fast:
        obs = {"Energy": ham, "mx_tot": mx_tot, "mz_tot": mz_tot, "corrxx": corrxx, "corrzz": corrzz}

    return obs


import jax.numpy as jnp


def get_sampler_mixed(hi, hi_hi, lattice, args, ham=None):
    sa_diag = None
    N = lattice.n_nodes
    sa_dtype = jnp.int8
    # sa_dtype = jnp.float32

    if args.real and args.dtype in [jnp.float32, jnp.float64]:
        from netketx.sampler import MetropolisSamplerReal as MetropolisSampler
        from netketx.sampler import ExactSampler, MetropolisLocal, MetropolisExchange, MetropolisHamiltonian
    else:
        from netket.sampler import MetropolisSampler
        from netket.sampler import ExactSampler, MetropolisLocal, MetropolisExchange, MetropolisHamiltonian

    if args.exchange_sampler and N % 2 == 0:
        print("Using Exchange sampler for mixed sampler")
        sa_graph = nkx.sampler.rules.DoubledGraphSym(lattice)
        sa = MetropolisSampler(
            hi_hi, nkx.sampler.rules.CustomExchangeRule(graph=sa_graph, d_max=2), n_chains_per_rank=args.n_chains_per_rank, dtype=sa_dtype
        )
        sa_diag = MetropolisExchange(
            hi, graph=lattice, n_chains_per_rank=args.n_chains_per_rank_diag, d_max=2, machine_pow=1, dtype=sa_dtype
        )
        sa_name = "CustomEx"
        sa_diag_name = "DiagEx"
    elif args.custom_sampler:
        print("Using customized local sampler for mixed sampler")
        sa = MetropolisSampler(hi_hi, nkx.sampler.rules.CustomLocalRule(), n_chains_per_rank=args.n_chains_per_rank, dtype=sa_dtype)
        sa_name = "CustomLocal"
        if args.twolocal_diagsampler:
            print("Using customized two local diag sampler for mixed sampler")
            sa_diag = MetropolisSampler(
                hi, nkx.sampler.rules.TwoLocalRule(), n_chains_per_rank=args.n_chains_per_rank_diag, machine_pow=1, dtype=sa_dtype
            )
            sa_diag_name = "DiagTwoLocal"
        else:
            sa_diag = MetropolisLocal(hi, n_chains_per_rank=args.n_chains_per_rank_diag, machine_pow=1, dtype=sa_dtype)
            sa_diag_name = "DiagLocal"
    elif args.ham_sampler:
        print("Using Hamiltonian sampler for mixed sampler")
        ham_left = nk.operator.LocalOperator(hi_hi, ham.operators, ham.acting_on)
        ham_right = nk.operator.LocalOperator(hi_hi, ham.operators, [tuple(k + hi.size for k in c) for c in ham.acting_on])
        hamham = ham_left - ham_right.H
        sa = MetropolisHamiltonian(
            hi_hi,
            hamiltonian=hamham,
            n_chains_per_rank=args.n_chains_per_rank,
            machine_pow=2,
            dtype=sa_dtype,
        )
        sa_diag = MetropolisHamiltonian(hi, ham, n_chains_per_rank=args.n_chains_per_rank_diag, machine_pow=1, dtype=sa_dtype)
        sa_name = "Ham"
        sa_diag_name = "DiagHam"
    elif args.exact_sampler:
        print("Using exact sampler for mixed sampler")
        sa = ExactSampler(hi_hi, n_chains_per_rank=args.n_chains_per_rank, machine_pow=2, dtype=sa_dtype)
        sa_diag = ExactSampler(hi, n_chains_per_rank=args.n_chains_per_rank_diag, machine_pow=1, dtype=sa_dtype)
        sa_name = "Exact"
        sa_diag_name = "DiagExact"
    else:
        # default: MetropolisLocal
        print("Using Local sampler for mixed sampler")
        sa = MetropolisLocal(hi_hi, n_chains_per_rank=args.n_chains_per_rank, dtype=sa_dtype)
        sa_diag = MetropolisLocal(hi, n_chains_per_rank=args.n_chains_per_rank_diag, machine_pow=1, dtype=sa_dtype)
        sa_name = "Local"
        sa_diag_name = "DiagLocal"

    if args.ham_diagsampler:
        print("Using Hamiltonian diagsampler for mixed sampler")
        sa_diag = MetropolisHamiltonian(hi, ham, n_chains_per_rank=args.n_chains_per_rank_diag, machine_pow=1, dtype=sa_dtype)
        sa_diag_name = "DiagHam"

    if args.local_exchange_sampler:
        print("Using customized local/exchange sampler for mixed sampler")
        # sa = MetropolisSampler(hi_hi, nkx.sampler.rules.CustomLocalRule(), n_chains_per_rank=args.n_chains_per_rank, dtype=sa_dtype)
        # sa_name = "CustomLocal"
        sa_graph = nkx.sampler.rules.DoubledGraphSym(lattice)
        sa = MetropolisSampler(
            hi_hi, nkx.sampler.rules.LocalExchangeRule(graph=sa_graph, d_max=2), n_chains_per_rank=args.n_chains_per_rank, dtype=sa_dtype
        )
        sa_name = "LocalEx"
        sa_diag = MetropolisSampler(
            hi,
            nkx.sampler.rules.LocalExchangeRule(graph=lattice, d_max=2),
            n_chains_per_rank=args.n_chains_per_rank_diag,
            machine_pow=1,
            dtype=sa_dtype,
        )
        sa_diag_name = "DiagLocalEx"

    sampler_name = f"{sa_name}{sa_diag_name}nc{args.n_chains}ns{args.n_samples}nsd{args.n_samples_diag}"
    return sa, sa_diag, sampler_name


def get_sampler_pure(hi, lattice, args, ham=None):
    sa_dtype = jnp.int8
    # sa_dtype = jnp.float32

    if args.real and args.dtype in [jnp.float32, jnp.float64]:
        from netketx.sampler import MetropolisSamplerReal as MetropolisSampler
        from netketx.sampler import ExactSampler, MetropolisLocal, MetropolisExchange, MetropolisHamiltonian
    else:
        from netket.sampler import MetropolisSampler
        from netket.sampler import ExactSampler, MetropolisLocal, MetropolisExchange, MetropolisHamiltonian

    N = lattice.n_nodes
    if args.exchange_sampler and N % 2 == 0:
        print("Using Exchange sampler")
        sa = MetropolisExchange(hi, graph=lattice, n_chains_per_rank=args.n_chains_per_rank, d_max=2, dtype=sa_dtype)
        sa_name = "Ex"
    elif args.ham_sampler:
        print("Using Hamiltonian sampler")
        sa = MetropolisHamiltonian(hi, ham, n_chains_per_rank=args.n_chains_per_rank, dtype=sa_dtype)
        sa_name = "Ham"
    elif args.exact_sampler:
        print("Using exact sampler")
        sa = ExactSampler(hi, n_chains_per_rank=args.n_chains_per_rank, dtype=sa_dtype)
        sa_name = "Exact"
    else:
        # default: MetropolisLocal
        print("Using Local sampler")
        sa = MetropolisLocal(hi, n_chains_per_rank=args.n_chains_per_rank, dtype=sa_dtype)
        sa_name = "Local"

    sampler_name = f"{sa_name}nc{args.n_chains}ns{args.n_samples}"
    return sa, sampler_name


import optax


def get_optimizer(args):
    if args.use_scheduler:
        print(f"Using scheduler with {args.niters // 2} decay steps")
        modulus_schedule = optax.warmup_cosine_decay_schedule(
            init_value=args.lr * 0.1,
            peak_value=args.lr,
            warmup_steps=100,
            decay_steps=args.niters // 2,
            end_value=args.lr * 0.1,
        )
        lr_schedule = modulus_schedule
    else:
        lr_schedule = args.lr

    if args.preconditioner:
        print("Using SGD with Stochastic Reconfiguration preconditioner")
        op = optax.sgd(lr_schedule)
        # if noisy:
        #     op = optax.noisy_sgd(lr_schedule, eta=0.001)
        # preconditioner = nk.optimizer.SR(solver=nk.optimizer.solver.cholesky)
        preconditioner = nk.optimizer.SR(diag_shift=args.diag_shift)
        op_name = f"SGDlr{args.lr}SRds{args.diag_shift}niters{args.niters}"
    else:
        print("Using Adam optimizer")
        op = optax.adam(lr_schedule)
        preconditioner = None
        op_name = f"Adamlr{args.lr}niters{args.niters}"

    if args.sgd:
        print("Using SGD optimizer")
        op = optax.sgd(lr_schedule)
        preconditioner = None
        op_name = f"SGDlr{args.lr}niters{args.niters}"

    return op, preconditioner, op_name


def get_model_pure(hi, args):
    if args.model == "EPS":
        kernel_size = (args.width,) if "2D" not in args.problem else (args.width, args.width)
        strides_size = (args.strides,) if "2D" not in args.problem else (args.strides, args.strides)
        dilation_size = (args.dilation,) if "2D" not in args.problem else (args.dilation, args.dilation)
        padding = "CIRCULAR" if args.pbc else "SAME"

        ma = nkx.models.EPS(
            hilbert=hi,
            kernel_size=kernel_size,
            strides=strides_size,
            padding=padding,
            input_dilation=dilation_size,
            kernel_dilation=dilation_size,
            param_dtype=args.dtype,
        )
        ma_name = f"EPSw{args.width}d{args.dilation}s{args.strides}"
    elif args.model == "RBM":
        ma = nk.models.RBM(
            alpha=args.alpha_rbm,
            param_dtype=args.dtype,
            use_visible_bias=args.use_visible_bias,
            use_hidden_bias=args.use_hidden_bias,
        )
        ma_name = f"{args.model}a{args.alpha_rbm}vb{args.use_visible_bias}hb{args.use_hidden_bias}"
    elif args.model == "MPS":
        model_class = nkx.models.MPSPeriodic if args.pbc else nkx.models.MPSOpen
        ma = model_class(
            hilbert=hi,
            bond_dim=args.bond_dim_mps,
            param_dtype=args.dtype,
        )
        ma_name = f"{args.model}bd{args.bond_dim_mps}"
    elif args.model == "SnakeSBS":
        model_class = nkx.models.SnakeSBSPeriodic if args.pbc else nkx.models.SnakeSBSOpen
        ma = model_class(
            hilbert=hi,
            bond_dim=args.bond_dim_snakesbs,
            num_strings=args.num_strings_snakesbs,
            param_dtype=args.dtype,
        )
        ma_name = f"{args.model}s{args.num_strings_snakesbs}bd{args.bond_dim_snakesbs}"

    elif args.model == "SBSDiag":
        ma = nkx.models.SBSDiag(
            hilbert=hi,
            num_strings=args.num_strings_sbs_diag,
            bond_dim=args.bond_dim_sbs_diag,
            param_dtype=args.dtype,
        )
        ma_name = f"{args.model}s{args.num_strings_sbs_diag}bd{args.bond_dim_sbs_diag}"
    elif args.model == "Jastrow":
        ma = nkx.models.Jastrow(param_dtype=args.dtype)
        ma_name = f"{args.model}"

    return ma, ma_name


def get_model_mixed(hi, args):
    if args.model == "EPDO":
        kernel_size = (args.width,) if "2D" not in args.problem else (args.width, args.width)
        strides_size = (args.strides,) if "2D" not in args.problem else (args.strides, args.strides)
        dilation_size = (args.dilation,) if "2D" not in args.problem else (args.dilation, args.dilation)
        padding = "CIRCULAR" if args.pbc else "SAME"
        ma = nkx.models.EPDO(
            hilbert=hi,
            kernel_size=kernel_size,
            strides=strides_size,
            padding=padding,
            input_dilation=dilation_size,
            kernel_dilation=dilation_size,
            kraus_dim=args.kraus_dim,
            param_dtype=args.dtype,
        )
        ma_name = f"{args.model}w{args.width}s{args.strides}d{args.dilation}kd{args.kraus_dim}"
    elif args.model == "NDM":
        ma = nk.models.NDM(
            alpha=args.alpha_ndm,
            beta=args.beta_ndm,
            use_visible_bias=args.use_visible_bias,
            use_hidden_bias=args.use_hidden_bias,
            use_ancilla_bias=args.use_ancilla_bias,
        )
        ma_name = f"{args.model}a{args.alpha_ndm}b{args.beta_ndm}vb{args.use_visible_bias}hb{args.use_hidden_bias}ab{args.use_ancilla_bias}"
    elif args.model == "MPDO":
        model_class = nkx.models.MPDOPeriodic if args.pbc else nkx.models.MPDOOpen
        ma = model_class(
            hilbert=hi,
            bond_dim=args.bond_dim_mpdo,
            kraus_dim=args.kraus_dim,
            param_dtype=args.dtype,
        )
        ma_name = f"{args.model}bd{args.bond_dim_mpdo}kd{args.kraus_dim}"
    elif args.model == "MPDO":
        model_class = nkx.models.MPDOPeriodic if args.pbc else nkx.models.MPDOOpen
        ma = model_class(
            hilbert=hi,
            bond_dim=args.bond_dim_mpdo,
            kraus_dim=args.kraus_dim,
            param_dtype=args.dtype,
        )
        ma_name = f"{args.model}bd{args.bond_dim_mpdo}kd{args.kraus_dim}"
    elif args.model == "SnakeSBDO":
        model_class = nkx.models.SnakeSBDOPeriodic if args.pbc else nkx.models.SnakeSBDOOpen
        ma = model_class(
            hilbert=hi,
            bond_dim=args.bond_dim_snakesbdo,
            kraus_dim=args.kraus_dim,
            num_strings=args.num_strings_snakesbdo,
            param_dtype=args.dtype,
        )
        ma_name = f"{args.model}s{args.num_strings_snakesbdo}bd{args.bond_dim_snakesbdo}kd{args.kraus_dim}"
    elif args.model == "SBDODiag":
        ma = nkx.models.SBDODiag(
            hilbert=hi,
            num_strings=args.num_strings_sbdo_diag,
            bond_dim=args.bond_dim_sbdo_diag,
            kraus_dim=args.kraus_dim,
            param_dtype=args.dtype,
        )
        ma_name = f"{args.model}ns{args.num_strings_sbdo_diag}bd{args.bond_dim_sbdo_diag}kd{args.kraus_dim}"

    return ma, ma_name


def get_mixed_task_name(args):
    if args.entropy_mode:
        print("## Mode: entropy maximization")
        task_name = "ENTROPY"
    elif args.beta_mode:
        print("## Mode: FreeEnergy(Beta) minimization")
        args.multiplier = args.hundredbeta / 100.0 if args.hundredbeta > 0 else args.tenbeta / 10.0
        task_name = f"BETA{args.multiplier:.2f}" if args.hundredbeta > 0 else f"BETA{args.multiplier:.1f}"
        if args.hundredbeta_previous > 0:
            args.multiplier_previous = args.hundredbeta_previous / 100.0
            task_name_previous = f"BETA{args.multiplier_previous:.2f}"
        elif args.tenbeta_previous > 0:
            args.multiplier_previous = args.tenbeta_previous / 10.0
            task_name_previous = f"BETA{args.multiplier_previous:.1f}"
        else:
            task_name_previous = task_name
    elif args.lamda_mode:
        print("## Mode: FreeEnergy(LAMDA) minimization")
        args.multiplier = args.lamda
        if args.ten_energy_density > 0.0:
            args.E_density = -args.ten_energy_density / 10.0
            args.E = -args.ten_energy_density / 10.0 * args.N
        else:
            args.E_density = -args.energy / args.N
            args.E = -args.energy
        task_name = f"LAMDA{args.multiplier}Edensity{args.E_density}"
    elif args.energy_mode:
        print("## Mode: Energy minimization")
        task_name = "ENERGY"

    return args, task_name, task_name_previous
