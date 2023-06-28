import argparse

_parser_locked = False


def get_parser_mixed():
    parser = argparse.ArgumentParser()
    ### Hamiltonian parameters

    group = parser.add_argument_group("hamiltonian parameters")
    group.add_argument("--n", required=False, type=int, default=10, dest="N", help="System size (number of sites)")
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
        help="Hamiltonian problem type",
    )
    group.add_argument("--h", required=False, type=float, default=1.0, dest="h", help="Transverse field strength (h) in the Ising model")
    group.add_argument("--J", required=False, type=float, default=1.0, dest="J", help="Coupling strength (J) in the Ising model")
    group.add_argument("--J1", required=False, type=float, default=1.0, dest="J1", help="First coupling strength (J1) in the J1-J2 model")
    group.add_argument("--J2", required=False, type=float, default=0.0, dest="J2", help="Second coupling strength (J2) in the J1-J2 model")
    group.add_argument(
        "--hx", required=False, type=float, default=-1.05, dest="hx", help="Longitudinal field strength (hx) in the non-integrable Ising model"
    )
    group.add_argument(
        "--hz", required=False, type=float, default=0.5, dest="hz", help="Transverse field strength (hz) in the non-integrable Ising model"
    )

    group.add_argument(
        "--signrule",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sign_rule",
        help="Enable sign rule (True) or disable (False)",
    )
    group.add_argument(
        "--totalsz",
        required=False,
        type=lambda x: float(x),
        default=None,
        dest="total_sz",
        help="Constrain total Sz to 0 (0) or no constraint (None)",
    )
    group.add_argument(
        "--pbc",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="pbc",
        help="Use periodic boundary conditions (True) or open boundary conditions (False)",
    )

    group.add_argument(
        "--obs_fast",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="obs_fast",
        help="Use fast observable (True) or slow observable (False)",
    )

    ### Variational state parameters
    group = parser.add_argument_group("variational state generic parameters")
    group.add_argument(
        "--kraus_dim",
        required=False,
        type=int,
        default=2,
        dest="kraus_dim",
        help="Kraus Dimension",
    )
    group.add_argument(
        "--sym",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sym",
        help="Use symmetric variational state (True) or not (False)",
    )
    group.add_argument(
        "--dtype",
        type=str,
        default="float64",
        choices=["float32", "float64", "complex64", "complex128"],
        help="Data type of variational state parameters",
    )
    group.add_argument(
        "--real",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="real",
        help="Real-to-Real model (True) or Otherwise (False)",
    )
    group.add_argument(
        "--logmode",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="logmode",
        help="Log model (True) or not (False)",
    )
    group.add_argument(
        "--filename",
        required=False,
        type=str,
        default=None,
        dest="filename_loadfrom",
        help="Load variational state parameters from a file",
    )
    parser.add_argument(
        "--start_from_identity",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="start_from_identity",
        help="start from identity matrix",
    )

    ### Variational state model parameters
    subparsers = parser.add_subparsers(help="Choose a variational state model", dest="model", required=True)

    sp_epdo = subparsers.add_parser("EPDO", help="Entangled Plaquette Density Operator (EPDO) parameters")
    sp_epdo.add_argument(
        "--width",
        required=False,
        type=int,
        default=3,
        dest="width",
        help="Width of the EPDO",
    )
    sp_epdo.add_argument(
        "--strides",
        required=False,
        type=int,
        default=1,
        dest="strides",
        help="Strides of the EPDO",
    )
    sp_epdo.add_argument(
        "--dilation",
        required=False,
        type=int,
        default=1,
        dest="dilation",
        help="Dilation of the EPDO",
    )

    sp_ndm = subparsers.add_parser("NDM", help="Neural Density Matrix (NDM) parameters")
    sp_ndm.add_argument(
        "--alpha_ndm",
        required=False,
        type=float,
        default=1.0,
        dest="alpha_ndm",
        help="Alpha parameter of the NDM",
    )
    sp_ndm.add_argument(
        "--beta_ndm",
        required=False,
        type=float,
        default=1.0,
        dest="beta_ndm",
        help="Beta parameter of the NDM",
    )
    sp_ndm.add_argument(
        "--vb",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="use_visible_bias",
        help="Use visible bias in NDM (True) or not (False)",
    )
    sp_ndm.add_argument(
        "--hb",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_hidden_bias",
        help="Use hidden bias in NDM (True) or not (False)",
    )
    sp_ndm.add_argument(
        "--ab",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_ancilla_bias",
        help="Use ancilla bias in NDM (True) or not (False)",
    )
    sp_ndm.add_argument(
        "--alpha_ndm_load_from",
        required=False,
        type=float,
        default=1.0,
        dest="alpha_ndm_load_from",
        help="Alpha parameter of the NDM to be loaded from a previous run",
    )
    sp_ndm.add_argument(
        "--beta_ndm_load_from",
        required=False,
        type=float,
        default=1.0,
        dest="beta_ndm_load_from",
        help="Beta parameter of the NDM  to be loaded from a previous run",
    )

    sp_mpdo = subparsers.add_parser("MPDO", help="Matrix Product Density Operator (MPDO) parameters")
    sp_mpdo.add_argument(
        "--bond_dim_mpdo",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_mpdo",
        help="Bond dimension of the MPDO",
    )
    sp_mpdo.add_argument(
        "--bond_dim_mpdo_load_from",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_mpdo_load_from",
        help="Bond dimension of the MPDO to load from a previous run",
    )

    sp_snakesbdo = subparsers.add_parser("SnakeSBDO", help="Snake-shaped String Bond Density Operator (SnakeSBDO) parameters")
    sp_snakesbdo.add_argument(
        "--bond_dim_snakesbdo",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_snakesbdo",
        help="Bond dimension of SnakeSBDO",
    )
    sp_snakesbdo.add_argument(
        "--num_strings_snakesbdo",
        required=False,
        type=int,
        default=4,
        dest="num_strings_snakesbdo",
        help="Number of strings in the SnakeSBDO",
    )
    sp_sbdo = subparsers.add_parser("SBDO", help="String Bond Density Operator (SBDO) parameters")
    sp_sbdo.add_argument(
        "--bond_dim_sbdo",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_sbdo",
        help="Bond dimension of SBDO",
    )
    sp_sbdo.add_argument(
        "--num_strings_sbdo",
        required=False,
        type=int,
        default=3,
        dest="num_strings_sbdo",
        help="Number of strings in the SBDO",
    )
    sp_sbdo_diag = subparsers.add_parser("SBDODiag", help="Diagonal String Bond Density Operator (SBDODiag) parameters")
    sp_sbdo_diag.add_argument(
        "--bond_dim_sbdo_diag",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_sbdo_diag",
        help="Bond dimension of SBDODiag",
    )
    sp_sbdo_diag.add_argument(
        "--num_strings_sbdo_diag",
        required=False,
        type=int,
        default=3,
        dest="num_strings_sbdo_diag",
        help="Number of strings in the SBDODiag",
    )

    ## Mode parameters
    group_mode = parser.add_mutually_exclusive_group(required=True)
    group_mode.add_argument("--energy_mode", action="store_true", dest="energy_mode", help="Enable energy mode")
    group_mode.add_argument("--entropy_mode", action="store_true", dest="entropy_mode", help="Enable entropy mode")
    group_mode.add_argument("--beta_mode", action="store_true", dest="beta_mode", help="Enable beta mode")
    group_mode.add_argument("--lamda_mode", action="store_true", dest="lamda_mode", help="Enable lamda mode")

    group = parser.add_argument_group("choose from modes: energy, entropy, freeEnergy(Beta), freeEnergy(Lamda)")

    ### entropy mode
    group.add_argument(
        "--monitor_entropy",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="monitor_entropy",
        help="Monitor entropy only (True) or not (False, default)",
    )

    ### beta mode
    group.add_argument(
        "--ten_beta",
        required=False,
        type=float,
        default=-1,
        dest="tenbeta",
        help="10 times beta (1/temperature)",
    )
    group.add_argument(
        "--hundred_beta",
        required=False,
        type=float,
        default=-1,
        dest="hundredbeta",
        help="100 times beta (1/temperature)",
    )
    group.add_argument(
        "--ten_beta_previous",
        required=False,
        type=float,
        default=0,
        dest="tenbeta_previous",
        help="10 times beta (1/temperature)",
    )
    group.add_argument(
        "--hundred_beta_previous",
        required=False,
        type=float,
        default=0,
        dest="hundredbeta_previous",
        help="100 times beta (1/temperature)",
    )

    group.add_argument(
        "--beta_step",
        required=False,
        type=float,
        default=0,
        dest="tenbeta_max",
        help="10 times beta (1/temperature)",
    )
    group.add_argument(
        "--ten_beta_min",
        required=False,
        type=float,
        default=0,
        dest="tenbeta_min",
        help="10 times beta (1/temperature)",
    )
    group.add_argument(
        "--ten_beta_max",
        required=False,
        type=float,
        default=-1,
        dest="tenbeta_max",
        help="10 times beta (1/temperature)",
    )
    group.add_argument(
        "--hundred_beta_min",
        required=False,
        type=float,
        default=0,
        dest="hundredbeta_min",
        help="100 times beta (1/temperature)",
    )
    group.add_argument(
        "--hundred_beta_max",
        required=False,
        type=float,
        default=-1,
        dest="hundredbeta_max",
        help="100 times beta (1/temperature)",
    )
    group.add_argument(
        "--monitor_freeenergy",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="monitor_free_energy",
        help="Monitor free energy (True) or not (False, default)",
    )

    ### lamda mode
    group.add_argument(
        "--lamda",
        required=False,
        type=float,
        default=1001,
        dest="lamda",
        help="Lagrange multiplier value",
    )
    group.add_argument(
        "--energy_density",
        required=False,
        type=float,
        default=5,
        dest="energy",
        help="Negative targeted energy density",
    )
    group.add_argument(
        "--ten_energy_density",
        required=False,
        type=float,
        default=5,
        dest="ten_energy_density",
        help="Negative 10 times targeted energy density",
    )
    group.add_argument(
        "--monitor_finite_energy",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="monitor_finite_energy",
        help="Monitor finite energy (True) or not (False, default)",
    )

    ### Sampler parameters
    group = parser.add_argument_group("sampler parameters")
    group.add_argument(
        "--nsamples",
        required=False,
        type=int,
        default=4096,
        dest="n_samples",
        help="Number of samples to be used in the sampler",
    )
    group.add_argument(
        "--nsamplesdiag",
        required=False,
        type=int,
        default=2048,
        dest="n_samples_diag",
        help="Number of diagonal samples to be used in the sampler",
    )
    group.add_argument(
        "--nchains",
        required=False,
        type=int,
        default=32,
        dest="n_chains",
        help="Number of Markov chains per rank",
    )
    group.add_argument(
        "--nchains_diag",
        required=False,
        type=int,
        default=0,
        dest="n_chains_diag",
        help="Number of Markov chains per rank",
    )

    group.add_argument(
        "--custom_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="custom_sampler",
        help="Use customized MetropolisLocal sampler (default: True)",
    )
    group.add_argument(
        "--exchange_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="exchange_sampler",
        help="Use MetropolisExchange sampler (default: False)",
    )
    group.add_argument(
        "--local_exchange_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="local_exchange_sampler",
        help="Use customized/combined MetropolisLocal + MetropolisExchange sampler",
    )
    group.add_argument(
        "--ham_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="ham_sampler",
        help="Use MetropolisHamiltonian sampler (default: False)",
    )
    group.add_argument(
        "--ham_diagsampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="ham_diagsampler",
        help="Use MetropolisHamiltonian diagonal sampler (default: False)",
    )
    group.add_argument(
        "--exact_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="exact_sampler",
        help="Use Exact sampler (default: False)",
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
        default=None,
        dest="chunk_size",
        help="Size of the chunks for parallel processing",
    )
    group.add_argument(
        "--chunk_size_diag", required=False, type=int, default=None, dest="chunk_size_diag", help="Chunk size for splitting the diagonal computation"
    )
    group.add_argument(
        "--cpu",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="cpu",
        help="Use CPU (true) or GPU (false) for computation",
    )

    ## Optimizer parameters
    group = parser.add_argument_group("optimizer parameters")
    group.add_argument(
        "--lr",
        required=False,
        type=float,
        default=0.03,
        dest="lr",
        help="Learning rate for the optimizer",
    )
    group.add_argument("--niters", required=False, type=int, default=5, dest="niters", help="Number of optimization iterations")
    group.add_argument("--continue_niters", type=int, default=0, help="Number of iterations to continue the optimization")
    group.add_argument(
        "--decrease_lr",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="decrease_lr",
        help="whether to decrease the learning rate",
    )

    group.add_argument(
        "--preconditioner",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="preconditioner",
        help="Use stochastic reconfiguration preconditioner (True) or not (False)",
    )
    group.add_argument(
        "--sgd",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sgd",
        help="Use stochastic gradient descent optimizer (True) or not (False)",
    )
    group.add_argument(
        "--diagshift",
        required=False,
        type=float,
        default=0.01,
        dest="diag_shift",
        help="Diagonal shift value in the stochastic reconfiguration",
    )
    group.add_argument(
        "--use_scheduler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_scheduler",
        help="Use learning rate scheduler (True) or not (False)",
    )

    return parser


def get_parser_pure():
    parser = argparse.ArgumentParser()
    ### Hamiltonian parameters

    group = parser.add_argument_group("hamiltonian parameters")
    group.add_argument("--n", required=False, type=int, default=10, dest="N", help="System size (default: 10)")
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
        help="Problem Hamiltonian (default: niIsing1D)",
    )
    group.add_argument("--h", required=False, type=float, default=1.0, dest="h", help="Transverse field strength (h) in the Ising model")
    group.add_argument("--J", required=False, type=float, default=1.0, dest="J", help="Coupling strength (J) in the Ising model")
    group.add_argument("--J1", required=False, type=float, default=1.0, dest="J1", help="First coupling strength (J1) in the J1-J2 model")
    group.add_argument("--J2", required=False, type=float, default=0.0, dest="J2", help="Second coupling strength (J2) in the J1-J2 model")
    group.add_argument(
        "--hx", required=False, type=float, default=-1.05, dest="hx", help="Longitudinal field strength (hx) in the non-integrable Ising model"
    )
    group.add_argument(
        "--hz", required=False, type=float, default=0.5, dest="hz", help="Transverse field strength (hz) in the non-integrable Ising model"
    )

    group.add_argument(
        "--signrule",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sign_rule",
        help="Enable sign rule (True) or disable (False)",
    )
    group.add_argument(
        "--totalsz",
        required=False,
        type=lambda x: float(x),
        default=None,
        dest="total_sz",
        help="Constrain total Sz to 0 (0) or no constraint (None)",
    )
    group.add_argument(
        "--pbc",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="pbc",
        help="Use periodic boundary conditions (True) or open boundary conditions (False)",
    )

    group.add_argument(
        "--obs_fast",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="obs_fast",
        help="Use fast observable (True) or slow observable (False)",
    )

    ### Variational state parameters
    group = parser.add_argument_group("variational state generic parameters")
    group.add_argument(
        "--sym",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sym",
        help="Symmetric variational state (True) or not (False, default)",
    )
    group.add_argument(
        "--dtype",
        type=str,
        default="float64",
        choices=["float32", "float64", "complex64", "complex128"],
        help="Parameter data type (default: float64)",
    )
    group.add_argument(
        "--real",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="real",
        help="Real-to-Real model (True) or Otherwise (False)",
    )
    group.add_argument(
        "--filename",
        required=False,
        type=str,
        default=None,
        dest="filename_loadfrom",
        help="Load variational state from file (default: None)",
    )

    ### Variational state model parameters
    subparsers = parser.add_subparsers(help="Variational state model parameters", dest="model", required=True)
    sp_eps = subparsers.add_parser("EPS", help="Entangled Plaquette States (EPS) parameters")
    sp_eps.add_argument(
        "--width",
        required=False,
        type=int,
        default=3,
        dest="width",
        help="Width of the EPS lattice",
    )
    sp_eps.add_argument(
        "--strides",
        required=False,
        type=int,
        default=1,
        dest="strides",
        help="Strides of the EPS lattice",
    )
    sp_eps.add_argument(
        "--dilation",
        required=False,
        type=int,
        default=1,
        dest="dilation",
        help="Dilation of the EPS lattice",
    )

    sp_rbm = subparsers.add_parser("RBM", help="Restricted Boltzmann Machine (RBM) parameters")
    sp_rbm.add_argument(
        "--alpha_rbm",
        required=False,
        type=float,
        default=1.0,
        dest="alpha_rbm",
        help="Alpha parameter of the RBM",
    )
    sp_rbm.add_argument(
        "--vb",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="use_visible_bias",
        help="Use visible bias (true) or not (false)",
    )
    sp_rbm.add_argument(
        "--hb",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_hidden_bias",
        help="Use hidden bias (true) or not (false)",
    )
    sp_rbm.add_argument(
        "--alpha_rbm_load_from",
        required=False,
        type=float,
        default=1.0,
        dest="alpha_rbm_load_from",
        help="Alpha parameter of the RBM to be loaded from file",
    )

    sp_mps = subparsers.add_parser("MPS", help="Matrix Product States (MPS) parameters")
    sp_mps.add_argument(
        "--bond_dim_mps",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_mps",
        help="Bond dimension of the MPS",
    )
    sp_mps.add_argument(
        "--bond_dim_mps_load_from",
        required=False,
        type=int,
        default=0,
        dest="bond_dim_mps_load_from",
        help="Bond dimension of the MPS to be loaded from file",
    )

    sp_snakesbs = subparsers.add_parser("SnakeSBS", help="Snake String-Bond States (SnakeSBS) parameters")
    sp_snakesbs.add_argument(
        "--bond_dim_snakesbs",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_snakesbs",
        help="Bond dimension of the SnakeSBS",
    )
    sp_snakesbs.add_argument(
        "--num_strings_snakesbs",
        required=False,
        type=int,
        default=4,
        dest="num_strings_snakesbs",
        help="Number of strings in the SnakeSBS",
    )

    sp_sbs = subparsers.add_parser("SBS", help="String-Bond States (SBS) parameters")
    sp_sbs.add_argument(
        "--bond_dim_sbs",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_sbs",
        help="Bond dimension of the SBS",
    )
    sp_sbs.add_argument(
        "--num_strings_sbs",
        required=False,
        type=int,
        default=3,
        dest="num_strings_sbs",
        help="Number of strings in the SBS",
    )

    sp_sbs_diag = subparsers.add_parser("SBSDiag", help="Diagonal String-Bond States (SBSDiag) parameters")
    sp_sbs_diag.add_argument(
        "--bond_dim_sbs_diag",
        required=False,
        type=int,
        default=3,
        dest="bond_dim_sbs_diag",
        help="Bond dimension of the SBSDiag",
    )
    sp_sbs_diag.add_argument(
        "--num_strings_sbs_diag",
        required=False,
        type=int,
        default=3,
        dest="num_strings_sbs_diag",
        help="Number of strings in the SBSDiag",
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
        help="Number of samples to be generated",
    )
    group.add_argument(
        "--nchains",
        required=False,
        type=int,
        default=8,
        dest="n_chains",
        help="Number of Markov chains per rank",
    )
    group.add_argument(
        "--custom_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="custom_sampler",
        help="Use customized MetropolisLocal sampler",
    )
    group.add_argument(
        "--exchange_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="exchange_sampler",
        help="Use MetropolisExchange sampler",
    )
    group.add_argument(
        "--local_exchange_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="local_exchange_sampler",
        help="Use customized/combined MetropolisLocal + MetropolisExchange sampler",
    )
    group.add_argument(
        "--ham_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="ham_sampler",
        help="Use MetropolisHamiltonian sampler",
    )
    group.add_argument(
        "--exact_sampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="exact_sampler",
        help="Use Exact sampler",
    )
    group.add_argument(
        "--twolocal_diagsampler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="twolocal_diagsampler",
        help="Use two local diagonal sampler",
    )

    ## VQS parameters
    group = parser.add_argument_group("variational quantum state parameters")
    group.add_argument(
        "--chunk_size",
        required=False,
        type=int,
        default=None,
        dest="chunk_size",
        help="Size of the chunks for parallel processing",
    )
    group.add_argument(
        "--cpu",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="cpu",
        help="Use CPU (true) or GPU (false) for computation",
    )

    ## Optimizer parameters
    group = parser.add_argument_group("optimizer parameters")
    group.add_argument(
        "--lr",
        required=False,
        type=float,
        default=0.03,
        dest="lr",
        help="Learning rate for the optimizer",
    )
    group.add_argument("--niters", required=False, type=int, default=5, dest="niters", help="Number of optimization iterations")
    group.add_argument("--continue_niters", type=int, default=0, help="Number of iterations to continue the optimization")
    group.add_argument(
        "--decrease_lr",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="decrease_lr",
        help="whether to decrease the learning rate",
    )

    group.add_argument(
        "--preconditioner",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=True,
        dest="preconditioner",
        help="Use stochastic reconfiguration preconditioner",
    )
    group.add_argument(
        "--sgd",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="sgd",
        help="Use stochastic gradient descent optimizer",
    )
    group.add_argument(
        "--diagshift",
        required=False,
        type=float,
        default=0.01,
        dest="diag_shift",
        help="Diagonal shift in the stochastic reconfiguration",
    )
    group.add_argument(
        "--use_scheduler",
        required=False,
        type=lambda x: (str(x).lower() == "true"),
        default=False,
        dest="use_scheduler",
        help="Use scheduler for adjusting the learning rate",
    )

    return parser


def lock_parser():
    global _parser_locked
    _parser_locked = True
