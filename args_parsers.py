import argparse

_parser_locked = False


def get_parser_mixed():
    parser = argparse.ArgumentParser()
    ### Hamiltonian parameters

    group = parser.add_argument_group("hamiltonian parameters")
    group.add_argument(
        "--n", required=False, type=int, default=10, dest="N", help="system size"
    )
    group.add_argument(
        "--problem",
        required=False,
        type=str,
        default="niIsing1D",
        dest="problem",
        choices=[
            "niIsing1D",
            "Ising1D",
            "Ising2D",
            "Heis1D",
            "Heis2D",
            "J1J21D",
            "J1J22D",
            "XY1D",
            "XY2D",
            "CSL2D",
        ],
        help="problem Hamiltonian",
    )
    group.add_argument(
        "--h",
        required=False,
        type=float,
        default=1.0,
        dest="h",
        help="h of the transverse field Ising model",
    )
    group.add_argument(
        "--J",
        required=False,
        type=float,
        default=1.0,
        dest="J",
        help="J of Ising model",
    )
    group.add_argument(
        "--J1",
        required=False,
        type=float,
        default=1.0,
        dest="J1",
        help="J1 of the J1-J2 model",
    )
    group.add_argument(
        "--J2",
        required=False,
        type=float,
        default=0.0,
        dest="J2",
        help="J2 of the J1-J2 model",
    )
    group.add_argument(
        "--hx",
        required=False,
        type=float,
        default=-1.05,
        dest="hx",
        help="hx of the non-integrable Ising model",
    )
    group.add_argument(
        "--hz",
        required=False,
        type=float,
        default=0.5,
        dest="hz",
        help="hz of the non-integrable Ising model",
    )
    group.add_argument(
        "--signrule",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sign_rule",
        help="sign rule",
    )
    group.add_argument(
        "--totalsz",
        required=False,
        type=lambda x: float(x),
        default=None,
        dest="total_sz",
        help="constraint totalsz = 0 (0) or not (None)",
    )
    group.add_argument(
        "--pbc",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="pbc",
        help="pbc(true) or obc(false)",
    )

    ### Variational state parameters
    group = parser.add_argument_group("variational state generic parameters")
    group.add_argument(
        "--kraus_dim",
        required=False,
        type=int,
        default=2,
        dest="kraus_dim",
        help="kraus_dim",
    )
    group.add_argument(
        "--sym",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sym",
        help="symmetric variational state",
    )
    group.add_argument(
        "--dtype",
        type=str,
        default="float64",
        choices=["float32", "float64", "complex64", "complex128"],
        help="parameter data type",
    )
    group.add_argument(
        "--filename",
        required=False,
        type=str,
        default=None,
        dest="filename_loadfrom",
        help="load from file",
    )

    ### Variational state model parameters
    subparsers = parser.add_subparsers(
        help="variational state model parameters", dest="model", required=True
    )

    sp_epdo = subparsers.add_parser("EPDO", help="EPDO parameters")
    sp_epdo.add_argument(
        "--width",
        required=False,
        type=int,
        default=3,
        dest="width",
        help="width of EPDO",
    )
    sp_epdo.add_argument(
        "--strides",
        required=False,
        type=int,
        default=1,
        dest="strides",
        help="strides of EPDO",
    )
    sp_epdo.add_argument(
        "--dilation",
        required=False,
        type=int,
        default=1,
        dest="dilation",
        help="dilation of EPDO",
    )

    sp_ndm = subparsers.add_parser("NDM", help="NDM parameters")
    sp_ndm.add_argument(
        "--alpha_ndm",
        required=False,
        type=float,
        default=1.0,
        dest="alpha_ndm",
        help="alpha of NDM",
    )
    sp_ndm.add_argument(
        "--beta_ndm",
        required=False,
        type=float,
        default=1.0,
        dest="beta_ndm",
        help="beta of NDM",
    )
    sp_ndm.add_argument(
        "--vb",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="use_visible_bias",
        help="use visible bias (true) or not (false)",
    )
    sp_ndm.add_argument(
        "--hb",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_hidden_bias",
        help="use hidden bias (true) or not (false)",
    )
    sp_ndm.add_argument(
        "--ab",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_ancilla_bias",
        help="use ancilla bias (true) or not (false)",
    )

    sp_mpdo = subparsers.add_parser("MPDO", help="MPDO parameters")
    sp_mpdo.add_argument(
        "--bond_dim_mpdo",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_mpdo",
        help="bond_dim of MPDO",
    )

    sp_snakesbdo = subparsers.add_parser("SnakeSBDO", help="SnakeSBDO parameters")
    sp_snakesbdo.add_argument(
        "--bond_dim_snakesbdo",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_snakesbdo",
        help="bond_dim of SnakeSBDO",
    )
    sp_snakesbdo.add_argument(
        "--num_strings_snakesbdo",
        required=False,
        type=int,
        default=4,
        dest="num_strings_snakesbdo",
        help="number of strings in SnakeSBDO",
    )

    sp_sbdo = subparsers.add_parser("SBDO", help="SBDO parameters")
    sp_sbdo.add_argument(
        "--bond_dim_sbdo",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_sbdo",
        help="bond_dim of SBDO",
    )
    sp_sbdo.add_argument(
        "--num_strings_sbdo",
        required=False,
        type=int,
        default=3,
        dest="num_strings_sbdo",
        help="number of strings in SBDO",
    )

    sp_sbdo_diag = subparsers.add_parser("SBDODiagonal", help="SBDODiagonal parameters")
    sp_sbdo_diag.add_argument(
        "--bond_dim_sbdo_diag",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_sbdo_diag",
        help="bond_dim of SBDO_Diag",
    )
    sp_sbdo_diag.add_argument(
        "--num_strings_sbdo_diag",
        required=False,
        type=int,
        default=3,
        dest="num_strings_sbdo_diag",
        help="number of strings in SBDO_Diag",
    )

    ## Mode parameters
    group_mode = parser.add_mutually_exclusive_group(required=True)
    group_mode.add_argument(
        "--energy_mode", action="store_true", dest="energy_mode", help="energy_mode"
    )
    group_mode.add_argument(
        "--entropy_mode", action="store_true", dest="entropy_mode", help="entropy_mode"
    )
    group_mode.add_argument(
        "--beta_mode", action="store_true", dest="beta_mode", help="beta_mode"
    )
    group_mode.add_argument(
        "--lamda_mode", action="store_true", dest="lamda_mode", help="lamda_mode"
    )

    group = parser.add_argument_group(
        "choose from modes: energy, entropy, freeEnergy(Beta), freeEnergy(Lamda)"
    )

    ### entropy mode
    group.add_argument(
        "--monitor_entropy",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="monitor_entropy",
        help="only monitor entropy (True) or not (False, default)",
    )

    ### beta mode
    group.add_argument(
        "--ten_beta",
        required=False,
        type=float,
        default=5,
        dest="tenbeta",
        help="10 * beta (1/tempeature)",
    )
    group.add_argument(
        "--hundred_beta",
        required=False,
        type=float,
        default=-1,
        dest="hundredbeta",
        help="100 * beta (1/tempeature)",
    )
    group.add_argument(
        "--monitor_freeenergy",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="monitor_free_energy",
        help="monitor free_energy (True) or not (False, default)",
    )

    ### lamda mode
    group.add_argument(
        "--lamda",
        required=False,
        type=float,
        default=1001,
        dest="lamda",
        help="lagrange multiplier",
    )
    group.add_argument(
        "--energy_density",
        required=False,
        type=float,
        default=5,
        dest="energy",
        help=" minus targeted energy",
    )
    group.add_argument(
        "--ten_energy_density",
        required=False,
        type=float,
        default=5,
        dest="ten_energy_density",
        help="minus 10 * targeted energy",
    )
    group.add_argument(
        "--monitor_finite_energy",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="monitor_finite_energy",
        help="monitor finite energy (True) or not (False, default)",
    )

    ### Sampler parameters
    group = parser.add_argument_group("sampler parameters")
    group.add_argument(
        "--nsamples",
        required=False,
        type=int,
        default=4096,
        dest="n_samples",
        help="number of samples",
    )
    group.add_argument(
        "--nsamplesdiag",
        required=False,
        type=int,
        default=2048,
        dest="n_samples_diag",
        help="number of diagonal samples",
    )
    group.add_argument(
        "--nchains",
        required=False,
        type=int,
        default=16,
        dest="n_chains",
        help="number of chains per rank",
    )

    group.add_argument(
        "--custom_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="custom_sampler",
        help="customized MetropolosLocal sampler",
    )
    group.add_argument(
        "--exchange_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="exchange_sampler",
        help="MetropolosExchange sampler",
    )
    group.add_argument(
        "--ham_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="ham_sampler",
        help="MetropolosHamiltonian sampler",
    )
    group.add_argument(
        "--ham_diagsampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="ham_diagsampler",
        help="MetropolosHamiltonian diagonal sampler",
    )
    group.add_argument(
        "--exact_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="exact_sampler",
        help="Exact sampler",
    )
    group.add_argument(
        "--twolocal_diagsampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="twolocal_diagsampler",
        help="Using two local diagnoal sampler",
    )
    ## VQS parameters
    group = parser.add_argument_group("variational quantum state parameters")
    group.add_argument(
        "--chunk_size",
        required=False,
        type=int,
        default=4096,
        dest="chunk_size",
        help="chunk_size",
    )
    group.add_argument(
        "--chunk_size_diag",
        required=False,
        type=int,
        default=2048,
        dest="chunk_size_diag",
        help="chunk_size_diag",
    )
    group.add_argument(
        "--cpu",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="cpu",
        help="cpu(true) or gpu(false)",
    )

    ## Optimizer parameters
    group = parser.add_argument_group("optimizer parameters")
    group.add_argument(
        "--lr",
        required=False,
        type=float,
        default=0.03,
        dest="lr",
        help="learning rate",
    )
    group.add_argument(
        "--niters",
        required=False,
        type=int,
        default=5,
        dest="n_iters",
        help="Number of iterations",
    )
    group.add_argument(
        "--preconditioner",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="preconditioner",
        help="stochastif reconfiguration",
    )
    group.add_argument(
        "--sgd",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sgd",
        help="stochastif gradient descent",
    )
    group.add_argument(
        "--diagshift",
        required=False,
        type=float,
        default=0.01,
        dest="diag_shift",
        help="diag_shift in the stochastic reconfiguration",
    )
    group.add_argument(
        "--use_scheduler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_scheduler",
        help="use scheduler for adjusting learning rate",
    )

    return parser


def get_parser_pure():
    parser = argparse.ArgumentParser()
    ### Hamiltonian parameters

    group = parser.add_argument_group("hamiltonian parameters")
    group.add_argument(
        "--n", required=False, type=int, default=10, dest="N", help="system size"
    )
    group.add_argument(
        "--problem",
        required=False,
        type=str,
        default="niIsing1D",
        dest="problem",
        choices=[
            "niIsing1D",
            "Ising1D",
            "Ising2D",
            "Heis1D",
            "Heis2D",
            "J1J21D",
            "J1J22D",
            "XY1D",
            "XY2D",
            "CSL2D",
        ],
        help="problem Hamiltonian",
    )
    group.add_argument(
        "--h",
        required=False,
        type=float,
        default=1.0,
        dest="h",
        help="h of the transverse field Ising model",
    )
    group.add_argument(
        "--J",
        required=False,
        type=float,
        default=1.0,
        dest="J",
        help="J of Ising model",
    )
    group.add_argument(
        "--hx",
        required=False,
        type=float,
        default=-1.05,
        dest="hx",
        help="hx of the non-integrable Ising model",
    )
    group.add_argument(
        "--hz",
        required=False,
        type=float,
        default=0.5,
        dest="hz",
        help="hz of the non-integrable Ising model",
    )
    group.add_argument(
        "--signrule",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sign_rule",
        help="sign rule",
    )
    group.add_argument(
        "--totalsz",
        required=False,
        type=lambda x: float(x),
        default=None,
        dest="total_sz",
        help="constraint totalsz = 0 (0) or not (None)",
    )
    group.add_argument(
        "--pbc",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="pbc",
        help="pbc(true) or obc(false)",
    )

    ### Variational state parameters
    group = parser.add_argument_group("variational state generic parameters")
    group.add_argument(
        "--sym",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sym",
        help="symmetric variational state",
    )
    group.add_argument(
        "--dtype",
        type=str,
        default="float64",
        choices=["float32", "float64", "complex64", "complex128"],
        help="parameter data type",
    )
    group.add_argument(
        "--filename",
        required=False,
        type=str,
        default=None,
        dest="filename_loadfrom",
        help="load from file",
    )

    ### Variational state model parameters
    subparsers = parser.add_subparsers(
        help="variational state model parameters", dest="model", required=True
    )
    sp_eps = subparsers.add_parser("EPS", help="EPS parameters")
    sp_eps.add_argument(
        "--width",
        required=False,
        type=int,
        default=3,
        dest="width",
        help="width of EPS",
    )
    sp_eps.add_argument(
        "--strides",
        required=False,
        type=int,
        default=1,
        dest="strides",
        help="strides of EPS",
    )
    sp_eps.add_argument(
        "--dilation",
        required=False,
        type=int,
        default=1,
        dest="dilation",
        help="dilation of EPS",
    )

    sp_rbm = subparsers.add_parser("RBM", help="RBM parameters")
    sp_rbm.add_argument(
        "--alpha_rbm",
        required=False,
        type=float,
        default=1.0,
        dest="alpha_rbm",
        help="alpha of RBM",
    )
    sp_rbm.add_argument(
        "--vb",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="use_visible_bias",
        help="use visible bias (true) or not (false)",
    )
    sp_rbm.add_argument(
        "--hb",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_hidden_bias",
        help="use hidden bias (true) or not (false)",
    )

    sp_mps = subparsers.add_parser("MPS", help="MPS parameters")
    sp_mps.add_argument(
        "--bond_dim_mps",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_mps",
        help="bond_dim of MPS",
    )

    sp_snakesbs = subparsers.add_parser("SnakeSBS", help="SnakeSBS parameters")
    sp_snakesbs.add_argument(
        "--bond_dim_snakesbs",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_snakesbs",
        help="bond_dim of SnakeSBS",
    )
    sp_snakesbs.add_argument(
        "--num_strings_snakesbs",
        required=False,
        type=int,
        default=4,
        dest="num_strings_snakesbs",
        help="number of strings in SnakeSBS",
    )

    sp_sbs = subparsers.add_parser("SBS", help="SBS parameters")
    sp_sbs.add_argument(
        "--bond_dim_sbs",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_sbs",
        help="bond_dim of sbs",
    )
    sp_sbs.add_argument(
        "--num_strings_sbs",
        required=False,
        type=int,
        default=3,
        dest="num_strings_sbs",
        help="number of strings in SBS",
    )

    sp_sbs_diag = subparsers.add_parser("SBSDiagonal", help="SBSDiagonal parameters")
    sp_sbs_diag.add_argument(
        "--bond_dim_sbs_diag",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_sbs_diag",
        help="bond_dim of sbs_diag",
    )
    sp_sbs_diag.add_argument(
        "--num_strings_sbs_diag",
        required=False,
        type=int,
        default=3,
        dest="num_strings_sbs_diag",
        help="number of strings in SBS",
    )

    sp_jastrow = subparsers.add_parser("Jastrow", help="Jastrow parameters")

    ### Sampler parameters
    group = parser.add_argument_group("sampler parameters")
    group.add_argument(
        "--nsamples",
        required=False,
        type=int,
        default=4096,
        dest="n_samples",
        help="number of samples",
    )
    group.add_argument(
        "--nchains",
        required=False,
        type=int,
        default=16,
        dest="n_chains",
        help="number of chains per rank",
    )

    group.add_argument(
        "--custom_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="custom_sampler",
        help="customized MetropolosLocal sampler",
    )
    group.add_argument(
        "--exchange_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="exchange_sampler",
        help="MetropolosExchange sampler",
    )
    group.add_argument(
        "--ham_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="ham_sampler",
        help="MetropolosHamiltonian sampler",
    )
    group.add_argument(
        "--exact_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="exact_sampler",
        help="Exact sampler",
    )
    group.add_argument(
        "--twolocal_diagsampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="twolocal_diagsampler",
        help="Using two local diagnoal sampler",
    )

    ## VQS parameters
    group = parser.add_argument_group("variational quantum state parameters")
    group.add_argument(
        "--chunk_size",
        required=False,
        type=int,
        default=4096,
        dest="chunk_size",
        help="chunk_size",
    )
    group.add_argument(
        "--cpu",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="cpu",
        help="cpu(true) or gpu(false)",
    )

    ## Optimizer parameters
    group = parser.add_argument_group("optimizer parameters")
    group.add_argument(
        "--lr",
        required=False,
        type=float,
        default=0.03,
        dest="lr",
        help="learning rate",
    )
    group.add_argument(
        "--niters",
        required=False,
        type=int,
        default=5,
        dest="n_iters",
        help="Number of iterations",
    )
    group.add_argument(
        "--preconditioner",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="preconditioner",
        help="stochastif reconfiguration",
    )
    group.add_argument(
        "--sgd",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sgd",
        help="stochastif gradient descent",
    )
    group.add_argument(
        "--diagshift",
        required=False,
        type=float,
        default=0.01,
        dest="diag_shift",
        help="diag_shift in the stochastic reconfiguration",
    )
    group.add_argument(
        "--use_scheduler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_scheduler",
        help="use scheduler for adjusting learning rate",
    )

    return parser


def lock_parser():
    global _parser_locked
    _parser_locked = True
