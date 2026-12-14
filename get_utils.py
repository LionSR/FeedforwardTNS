import netket as nk
import netketx as nkx
from math import isfinite, isqrt
import jax.numpy as jnp
from netket.operator.spin import sigmax, sigmay, sigmaz
import optax

from functools import partial
import jax.scipy as jsp

from netketx.utils.print import mpi_print as print


def get_ham(args, use_jax_ops=False):
    problem = args.problem
    if problem == "niIsing1D":
        params = (args.J, args.hx, args.hz)
    elif problem.startswith("Ising"):
        params = (args.J, args.h)
    elif problem.startswith("J1J2"):
        params = (args.J1, args.J2)
    elif problem == "CSL2D":
        params = (args.J, args.Jc)
    else:
        params = (args.J,)
    ham, hi, lattice, name = nkx.utils.get_ham_notebook(
        problem, args.N, params, args.pbc, args.totsz, getattr(args, "sign_rule", True)
    )
    if use_jax_ops and not isinstance(ham, nk.operator.DiscreteJaxOperator):
        ham = ham.to_jax_operator()
    return ham, hi, lattice, name


def get_obs(problem, ham, hi, lattice, obs_fast=False, use_jax_ops=False):
    """Build only requested observables; avoid quadratic products on the fast path."""
    N = lattice.n_nodes
    edges = list(lattice.edges())
    # Use the checkerboard sign on a square, not alternating flattened labels.
    L = isqrt(N) if problem.endswith("2D") else N
    signs = [(-1) ** (i // L + i % L) for i in range(N)]
    obs = {}
    xy = problem.startswith("XY")
    chiral = problem == "CSL2D"
    axes = [("x", sigmax), ("z", sigmaz)]
    if not obs_fast and (xy or chiral):
        axes.append(("y", partial(sigmay, dtype=jnp.complex128)))
    for axis, op in axes:
        ops = [op(hi, i) for i in range(N)]
        total = sum(ops)
        if axis != "y" or xy:
            obs[f"m{axis}_tot"] = total
            obs[f"m{axis}_tot_sign"] = sum(sign * o for sign, o in zip(signs, ops, strict=True))
            obs[f"corr{axis}{axis}"] = sum(ops[i] @ ops[j] for i, j in edges)
        if not obs_fast and "Ising" not in problem:
            obs[f"m{axis}_squared"] = total @ total
    if not obs_fast and chiral:
        obs["obs_chiral"] = nkx.operator.obs_chiral(L, hi)
    if use_jax_ops:
        return {key: op if isinstance(op, nk.operator.DiscreteJaxOperator) else op.to_jax_operator() for key, op in obs.items()}
    return obs


def get_sampler_mixed(hi, hi_hi, lattice, args, ham=None):
    sa_diag = None
    N = lattice.n_nodes
    sa_dtype = jnp.int8
    # sa_dtype = jnp.float32

    if args.log_mode:
        from netket.sampler import MetropolisSampler
        from netket.sampler import ExactSampler, MetropolisLocal, MetropolisExchange, MetropolisHamiltonian
    else:
        from netketx.sampler import MetropolisSamplerPsi as MetropolisSampler
        from netketx.sampler import ExactSampler, MetropolisLocal, MetropolisExchange, MetropolisHamiltonian

    common_args = {"hilbert": hi_hi, "n_chains": args.n_chains, "dtype": sa_dtype, "machine_pow": 2}
    common_args_diag = {"hilbert": hi, "n_chains": args.n_chains_diag, "dtype": sa_dtype, "machine_pow": 1}

    if args.exchange_sampler and N % 2 == 0:
        sa_graph = nkx.sampler.rules.DoubledGraphSym(lattice)
        sa = MetropolisSampler(rule=nkx.sampler.rules.CustomExchangeRule(graph=sa_graph, d_max=2), **common_args)
        sa_diag = MetropolisExchange(graph=lattice, d_max=2, **common_args_diag)
        sa_name = "CustomEx"
        sa_diag_name = "DiagEx"
    elif args.custom_sampler:
        sa = MetropolisSampler(rule=nkx.sampler.rules.CustomLocalRule(), **common_args)
        sa_name = "CustomLocal"
        if args.twolocal_sampler_diag:
            sa_diag = MetropolisSampler(rule=nkx.sampler.rules.TwoLocalRule(), **common_args_diag)
            sa_diag_name = "DiagTwoLocal"
        else:
            sa_diag = MetropolisLocal(**common_args_diag)
            sa_diag_name = "DiagLocal"
    elif args.ham_sampler:
        ham_left = nk.operator.LocalOperator(hi_hi, ham.operators, ham.acting_on)
        ham_right = nk.operator.LocalOperator(hi_hi, ham.operators, [tuple(k + hi.size for k in c) for c in ham.acting_on])
        hamham = ham_left - ham_right.H
        sa = MetropolisHamiltonian(hamiltonian=hamham, **common_args)
        sa_diag = MetropolisHamiltonian(hamiltonian=ham, **common_args_diag)
        sa_name = "Ham"
        sa_diag_name = "DiagHam"
    elif args.exact_sampler:
        sa = ExactSampler(**{k: v for k, v in common_args.items() if k != "n_chains"})
        sa_diag = ExactSampler(**{k: v for k, v in common_args_diag.items() if k != "n_chains"})
        sa_name = "Exact"
        sa_diag_name = "DiagExact"
    elif args.localpexchange_sampler:
        sa_graph = nkx.sampler.rules.DoubledGraphSym(lattice)
        sa = MetropolisSampler(rule=nkx.sampler.rules.CustomLocalExchangeRule(graph=sa_graph, d_max=2), **common_args)
        sa_name = "LocalEx"
        sa_diag = MetropolisSampler(rule=nkx.sampler.rules.LocalExchangeRule(graph=lattice, d_max=2), **common_args_diag)
        sa_diag_name = "DiagLocalEx"
    else:
        # default: MetropolisLocal
        sa = MetropolisLocal(**common_args)
        sa_diag = MetropolisLocal(**common_args_diag)
        sa_name = "Local"
        sa_diag_name = "DiagLocal"

    if args.ham_diagsampler:
        sa_diag = MetropolisHamiltonian(hamiltonian=ham, **common_args_diag)
        sa_diag_name = "DiagHam"

    print(f"Using {sa_name}+{sa_diag_name} sampler for mixed sampler")

    sampler_name = f"{sa_name}{sa_diag_name}nc{args.n_chains}ncd{args.n_chains_diag}ns{args.n_samples}nsd{args.n_samples_diag}"
    return sa, sa_diag, sampler_name


def get_sampler_pure(hi, lattice, args, ham=None):
    sa_dtype = jnp.int8
    # sa_dtype = jnp.float32

    if args.log_mode:
        # from netket.sampler import MetropolisSampler
        from netket.sampler import ExactSampler, MetropolisLocal, MetropolisExchange, MetropolisHamiltonian
    else:
        # from netketx.sampler import MetropolisSamplerPsi as MetropolisSampler
        from netketx.sampler import ExactSampler, MetropolisLocal, MetropolisExchange, MetropolisHamiltonian

    N = lattice.n_nodes
    common_args = {"hilbert": hi, "n_chains": args.n_chains, "dtype": sa_dtype}
    if args.exchange_sampler and N % 2 == 0:
        sa = MetropolisExchange(graph=lattice, d_max=2, **common_args)
        sa_name = "Ex"
    elif args.ham_sampler:
        sa = MetropolisHamiltonian(hamiltonian=ham, **common_args)
        sa_name = "Ham"
    elif args.exact_sampler:
        sa = ExactSampler(**{k: v for k, v in common_args.items() if k != "n_chains"})
        sa_name = "Exact"
    else:
        # default: MetropolisLocal
        sa = MetropolisLocal(**common_args)
        sa_name = "Local"

    print(f"Using {sa_name} sampler")

    sampler_name = f"{sa_name}nc{args.n_chains}ns{args.n_samples}"
    return sa, sampler_name


def get_optimizer(args):
    """Use Adam unless SR-preconditioned SGD or plain SGD is requested."""
    if args.use_sr and args.sgd:
        raise ValueError("--use_sr already uses SGD; omit --sgd to keep SR.")

    if args.use_scheduler:
        print(f"Using scheduler with {args.niters // 2} decay steps")
        modulus_schedule = optax.warmup_cosine_decay_schedule(
            init_value=args.lr * 0.1,
            peak_value=args.lr,
            warmup_steps=args.niters // 20,
            decay_steps=args.niters // 2,
            end_value=args.lr * 0.1,
        )
        lr_schedule = modulus_schedule
    else:
        lr_schedule = args.lr

    if args.use_sr:
        print("Using SGD with Stochastic Reconfiguration preconditioner")
        op = optax.sgd(lr_schedule)

        qgt = nk.optimizer.qgt if args.log_mode else nkx.optimizer.qgt
        solver = partial(jsp.sparse.linalg.cg, maxiter=1000, tol=1e-5)
        preconditioner = nk.optimizer.SR(
            qgt=qgt.QGTJacobianPyTree,
            holomorphic=False,
            diag_shift=args.diag_shift,
            solver=solver,
        )

        op_name = f"SGDlr{args.lr}SRds{args.diag_shift}"
    elif args.sgd:
        print("Using SGD optimizer")
        op = optax.sgd(lr_schedule)
        preconditioner = None
        op_name = f"SGDlr{args.lr}"
    else:
        print("Using Adam optimizer")
        op = optax.adam(lr_schedule)
        preconditioner = None
        op_name = f"Adamlr{args.lr}"

    op_name_load_from = None
    if args.niters_load_from:
        op_name_load_from = op_name + f"niters{args.niters_load_from}"
    else:
        op_name_load_from = op_name + f"niters{args.niters}"

    op_name += f"niters{args.niters}"

    return op, preconditioner, op_name, op_name_load_from


def get_model_pure(hi, args):
    ma_load_from = None
    ma_name_load_from = None
    common_args = {"param_dtype": args.dtype, "log_mode": args.log_mode}
    if args.model == "EPS":
        filter_shape = (args.width,) if "2D" not in args.problem else (args.width, args.width)
        window_strides = (args.stride,) if "2D" not in args.problem else (args.stride, args.stride)
        dilation_size = (args.dilation,) if "2D" not in args.problem else (args.dilation, args.dilation)
        padding = "CIRCULAR" if args.pbc else "VALID"  # "SAME"

        ma = nkx.models.EPS(
            hilbert=hi,
            filter_shape=filter_shape,
            window_strides=window_strides,
            padding=padding,
            lhs_dilation=dilation_size,
            rhs_dilation=dilation_size,
            **common_args,
        )
        ma_name = f"EPSw{args.width}d{args.dilation}s{args.stride}"
    elif args.model == "RBM":
        ma = nkx.models.RBM(
            alpha=args.alpha_rbm,
            use_visible_bias=args.use_visible_bias,
            use_hidden_bias=args.use_hidden_bias,
            **common_args,
        )
        ma_name = f"{args.model}a{args.alpha_rbm}vb{args.use_visible_bias}hb{args.use_hidden_bias}"
        if args.alpha_rbm_load_from:
            ma_load_from = nkx.models.RBM(
                alpha=args.alpha_rbm_load_from,
                use_visible_bias=args.use_visible_bias,
                use_hidden_bias=args.use_hidden_bias,
                **common_args,
            )
            ma_name_load_from = f"{args.model}a{args.alpha_rbm_load_from}vb{args.use_visible_bias}hb{args.use_hidden_bias}"
    elif args.model == "Jastrow":
        ma = nkx.models.Jastrow(**common_args)
        ma_name = f"{args.model}"
    elif args.model == "MPS":
        ma_class = nkx.models.MPSPeriodic if args.pbc else nkx.models.MPSOpen
        ma = ma_class(hilbert=hi, bond_dim=args.bond_dim_mps, **common_args)
        ma_name = f"{args.model}bd{args.bond_dim_mps}"
        if args.bond_dim_mps_load_from:
            ma_load_from = ma_class(hilbert=hi, bond_dim=args.bond_dim_mps_load_from, **common_args)
            ma_name_load_from = f"{args.model}bd{args.bond_dim_mps_load_from}"
    elif args.model == "LiftedSBS":
        ma_class = nkx.models.Lifted2DSBS
        ma = ma_class(
            hilbert=hi,
            bond_dim=args.bond_dim_liftedsbs,
            pbc=args.pbc,
            **common_args,
        )
        ma_name = f"{args.model}bd{args.bond_dim_liftedsbs}"
        if args.bond_dim_liftedsbs_load_from:
            ma_load_from = ma_class(
                hilbert=hi,
                bond_dim=args.bond_dim_liftedsbs_load_from,
                pbc=args.pbc,
                **common_args,
            )
            ma_name_load_from = f"{args.model}bd{args.bond_dim_liftedsbs_load_from}"
    elif args.model == "SnakeSBS":
        ma_class = nkx.models.SnakeSBS
        ma = ma_class(
            hilbert=hi,
            bond_dim=args.bond_dim_snakesbs,
            num_strings=args.num_strings_snakesbs,
            pbc=args.pbc,
            **common_args,
        )
        ma_name = f"{args.model}s{args.num_strings_snakesbs}bd{args.bond_dim_snakesbs}"
        if args.bond_dim_snakesbs_load_from:
            ma_load_from = ma_class(
                hilbert=hi,
                bond_dim=args.bond_dim_snakesbs_load_from,
                num_strings=args.num_strings_snakesbs,
                pbc=args.pbc,
                **common_args,
            )
            ma_name_load_from = f"{args.model}s{args.num_strings_snakesbs}bd{args.bond_dim_snakesbs_load_from}"
    elif args.model == "DiagSBS":
        ma = nkx.models.DiagSBS(hilbert=hi, num_strings=args.num_strings_diagsbs, bond_dim=args.bond_dim_diagsbs, **common_args)
        ma_name = f"{args.model}s{args.num_strings_diagsbs}bd{args.bond_dim_diagsbs}"
        if args.bond_dim_diagsbs_load_from:
            ma_load_from = nkx.models.DiagSBS(
                hilbert=hi, num_strings=args.num_strings_diagsbs, bond_dim=args.bond_dim_diagsbs_load_from, **common_args
            )
            ma_name_load_from = f"{args.model}s{args.num_strings_diagsbs}bd{args.bond_dim_diagsbs_load_from}"
        elif args.num_strings_diagsbs_load_from:
            ma_load_from = nkx.models.DiagSBS(
                hilbert=hi, num_strings=args.num_strings_diagsbs_load_from, bond_dim=args.bond_dim_diagsbs, **common_args
            )
            ma_name_load_from = f"{args.model}s{args.num_strings_diagsbs_load_from}bd{args.bond_dim_diagsbs}"
    elif args.model == "PEPS":
        ma_class = nkx.models.PEPSOpen
        ma = ma_class(hilbert=hi, bond_dim=args.bond_dim_peps, c=args.c_peps, **common_args)
        ma_name = f"{args.model}bd{args.bond_dim_peps}c{args.c_peps}"
        if args.bond_dim_peps_load_from:
            ma_load_from = ma_class(hilbert=hi, bond_dim=args.bond_dim_peps_load_from, c=args.c_peps, **common_args)
            ma_name_load_from = f"{args.model}bd{args.bond_dim_peps_load_from}c{args.c_peps}"
    elif args.model == "PEPSExact":
        ma_class = nkx.models.PEPSOpenExact
        ma = ma_class(hilbert=hi, bond_dim=args.bond_dim_peps_exact_load_from, **common_args)
        ma_name = f"{args.model}bd{args.bond_dim_peps_exact_load_from}"
        if args.bond_dim_peps_exact_load_from:
            ma_load_from = ma_class(hilbert=hi, bond_dim=args.bond_dim_peps_exact_load_from, **common_args)
            ma_name_load_from = f"{args.model}bd{args.bond_dim_peps_exact_load_from}"

    return ma, ma_name, ma_load_from, ma_name_load_from


def get_model_mixed(hi, args):
    ma_load_from = None
    ma_name_load_from = None
    common_args = {"param_dtype": args.dtype, "log_mode": args.log_mode}
    if args.model == "EPDO":
        filter_shape = (args.width,) if "2D" not in args.problem else (args.width, args.width)
        window_strides = (args.stride,) if "2D" not in args.problem else (args.stride, args.stride)
        dilation_size = (args.dilation,) if "2D" not in args.problem else (args.dilation, args.dilation)
        padding = "CIRCULAR" if args.pbc else "VALID"  # "SAME"
        ma = nkx.models.EPDO(
            hilbert=hi,
            filter_shape=filter_shape,
            window_strides=window_strides,
            padding=padding,
            lhs_dilation=dilation_size,
            rhs_dilation=dilation_size,
            kraus_dim=args.kraus_dim,
            **common_args,
        )
        ma_name = f"{args.model}w{args.width}s{args.stride}d{args.dilation}kd{args.kraus_dim}"
    elif args.model == "NDM":
        ma = nkx.models.NDM(
            alpha=args.alpha_ndm,
            beta=args.beta_ndm,
            use_visible_bias=args.use_visible_bias,
            use_hidden_bias=args.use_hidden_bias,
            use_ancilla_bias=args.use_ancilla_bias,
            **common_args,
        )
        ma_name = f"{args.model}a{args.alpha_ndm}b{args.beta_ndm}vb{args.use_visible_bias}hb{args.use_hidden_bias}ab{args.use_ancilla_bias}"
        if args.alpha_ndm_load_from and args.beta_ndm_load_from:
            ma_load_from = nkx.models.NDM(
                alpha=args.alpha_ndm_load_from,
                beta=args.beta_ndm_load_from,
                use_visible_bias=args.use_visible_bias,
                use_hidden_bias=args.use_hidden_bias,
                use_ancilla_bias=args.use_ancilla_bias,
                **common_args,
            )
            ma_name_load_from = f"{args.model}a{args.alpha_ndm_load_from}b{args.beta_ndm_load_from}vb{args.use_visible_bias}hb{args.use_hidden_bias}ab{args.use_ancilla_bias}"
    elif args.model == "MPDO":
        ma_class = nkx.models.MPDOPeriodic if args.pbc else nkx.models.MPDOOpen
        ma = ma_class(hilbert=hi, bond_dim=args.bond_dim_mpdo, kraus_dim=args.kraus_dim, **common_args)
        ma_name = f"{args.model}bd{args.bond_dim_mpdo}kd{args.kraus_dim}"
        if args.bond_dim_mpdo_load_from:
            ma_load_from = ma_class(hilbert=hi, bond_dim=args.bond_dim_mpdo_load_from, kraus_dim=args.kraus_dim, **common_args)
            ma_name_load_from = f"{args.model}bd{args.bond_dim_mpdo_load_from}kd{args.kraus_dim}"
    elif args.model == "LiftedSBDO":
        ma_class = nkx.models.Lifted2DSBDO
        ma = ma_class(
            hilbert=hi,
            bond_dim=args.bond_dim_liftedsbdo,
            kraus_dim=args.kraus_dim,
            pbc=args.pbc,
            **common_args,
        )
        ma_name = f"{args.model}bd{args.bond_dim_liftedsbdo}kd{args.kraus_dim}"
        if args.bond_dim_liftedsbdo_load_from:
            ma_load_from = ma_class(
                hilbert=hi,
                bond_dim=args.bond_dim_liftedsbdo_load_from,
                kraus_dim=args.kraus_dim,
                pbc=args.pbc,
                **common_args,
            )
            ma_name_load_from = f"{args.model}bd{args.bond_dim_liftedsbdo_load_from}kd{args.kraus_dim}"
    elif args.model == "SnakeSBDO":
        ma_class = nkx.models.SnakeSBDO
        ma = ma_class(
            hilbert=hi,
            bond_dim=args.bond_dim_snakesbdo,
            kraus_dim=args.kraus_dim,
            num_strings=args.num_strings_snakesbdo,
            pbc=args.pbc,
            **common_args,
        )
        ma_name = f"{args.model}s{args.num_strings_snakesbdo}bd{args.bond_dim_snakesbdo}kd{args.kraus_dim}"
        if args.bond_dim_snakesbdo_load_from:
            ma_load_from = ma_class(
                hilbert=hi,
                bond_dim=args.bond_dim_snakesbdo_load_from,
                kraus_dim=args.kraus_dim,
                num_strings=args.num_strings_snakesbdo,
                pbc=args.pbc,
                **common_args,
            )
            ma_name_load_from = f"{args.model}s{args.num_strings_snakesbdo}bd{args.bond_dim_snakesbdo_load_from}kd{args.kraus_dim}"
    elif args.model == "DiagSBDO":
        ma = nkx.models.DiagSBDO(
            hilbert=hi,
            num_strings=args.num_strings_sbdo_diag,
            bond_dim=args.bond_dim_sbdo_diag,
            kraus_dim=args.kraus_dim,
            **common_args,
        )
        ma_name = f"{args.model}ns{args.num_strings_sbdo_diag}bd{args.bond_dim_sbdo_diag}kd{args.kraus_dim}"
        if args.bond_dim_sbdo_diag_load_from:
            ma_load_from = nkx.models.DiagSBDO(
                hilbert=hi,
                num_strings=args.num_strings_sbdo_diag,
                bond_dim=args.bond_dim_sbdo_diag_load_from,
                kraus_dim=args.kraus_dim,
                **common_args,
            )
            ma_name_load_from = f"{args.model}ns{args.num_strings_sbdo_diag}bd{args.bond_dim_sbdo_diag_load_from}kd{args.kraus_dim}"
        elif args.num_strings_sbdo_diag_load_from:
            ma_load_from = nkx.models.DiagSBDO(
                hilbert=hi,
                num_strings=args.num_strings_sbdo_diag_load_from,
                bond_dim=args.bond_dim_sbdo_diag,
                kraus_dim=args.kraus_dim,
                **common_args,
            )
            ma_name_load_from = f"{args.model}ns{args.num_strings_sbdo_diag_load_from}bd{args.bond_dim_sbdo_diag}kd{args.kraus_dim}"
    elif args.model == "PEPDO":
        ma = nkx.models.PEPDOOpen(
            hilbert=hi,
            bond_dim=args.bond_dim_pepdo,
            kraus_dim=args.kraus_dim,
            c=args.c_pepdo,
            **common_args,
        )
        ma_name = f"{args.model}bd{args.bond_dim_pepdo}c{args.c_pepdo}kd{args.kraus_dim}"
        if args.bond_dim_pepdo_load_from:
            ma_load_from = nkx.models.PEPDOOpen(
                hilbert=hi,
                bond_dim=args.bond_dim_pepdo_load_from,
                kraus_dim=args.kraus_dim,
                c=args.c_pepdo,
                **common_args,
            )
            ma_name_load_from = f"{args.model}bd{args.bond_dim_pepdo_load_from}c{args.c_pepdo}kd{args.kraus_dim}"
    elif args.model == "PEPDOExact":
        ma = nkx.models.PEPDOOpenExact(hilbert=hi, bond_dim=args.bond_dim_pepdo_exact, kraus_dim=args.kraus_dim, **common_args)
        ma_name = f"{args.model}bd{args.bond_dim_pepdo_exact}kd{args.kraus_dim}"
        if args.bond_dim_pepdo_exact_load_from:
            ma_load_from = nkx.models.PEPDOOpenExact(hilbert=hi, bond_dim=args.bond_dim_pepdo_exact_load_from, kraus_dim=args.kraus_dim, **common_args)
            ma_name_load_from = f"{args.model}bd{args.bond_dim_pepdo_exact_load_from}kd{args.kraus_dim}"

    return ma, ma_name, ma_load_from, ma_name_load_from


def get_mixed_task_name(args):
    if sum((args.entropy_mode, args.beta_mode, args.lamda_mode, args.energy_mode)) != 1:
        raise ValueError("Select exactly one mixed-state mode.")

    task_name_previous = None
    args.multiplier = 0.0
    args.E = None
    if args.entropy_mode:
        print("## Mode: entropy maximization")
        task_name = "ENTROPY"
    elif args.beta_mode:
        print("## Mode: FreeEnergy(BETA) minimization")
        args.multiplier = args.hundredbeta / 100.0 if args.hundredbeta > 0 else args.tenbeta / 10.0
        task_name = f"BETA{args.multiplier:.2f}" if args.hundredbeta > 0 else f"BETA{args.multiplier:.1f}"
        if args.hundredbeta_previous > 0:
            args.multiplier_previous = args.hundredbeta_previous / 100.0
            task_name_previous = f"BETA{args.multiplier_previous:.2f}"
        elif args.tenbeta_previous > 0:
            args.multiplier_previous = args.tenbeta_previous / 10.0
            task_name_previous = f"BETA{args.multiplier_previous:.1f}"
    elif args.lamda_mode:
        print("## Mode: FreeEnergy(LAMDA) minimization")
        if not isfinite(args.lamda) or not isfinite(args.ten_energy_density):
            raise ValueError("--lamda and --ten_energy_density must be finite.")
        args.multiplier = args.lamda
        if args.ten_energy_density > 0.0:
            args.E_density = -args.ten_energy_density / 10.0
            args.E = args.E_density * args.N
        else:
            # The legacy --energy_density fallback supplies a negated total.
            args.E_density = -args.energy / args.N
            args.E = -args.energy
        if not isfinite(args.E):
            raise ValueError("The target energy must be finite.")
        task_name = f"LAMDA{args.multiplier}Edensity{args.E_density}"
    elif args.energy_mode:
        print("## Mode: Energy minimization")
        task_name = "ENERGY"

    return args, task_name, task_name_previous or task_name
