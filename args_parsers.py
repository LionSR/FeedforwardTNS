import argparse

_parser_locked = False


def get_parser_mixed():
    parser = argparse.ArgumentParser()
    # Hamiltonian parameters

    group = parser.add_argument_group("hamiltonian parameters")
    group.add_argument("--n", type=int, default=10, dest="N", help="Number of sites in the system")
    group.add_argument(
        "--problem",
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
        help="Type of Hamiltonian problem",
    )
    group.add_argument("--h", type=float, default=1.0, dest="h", help="Transverse field strength (h) in the Ising model")
    group.add_argument("--J", type=float, default=1.0, dest="J", help="Coupling strength (J) in the Ising model")
    group.add_argument("--J1", type=float, default=1.0, dest="J1", help="First coupling strength (J1) in the J1-J2 model")
    group.add_argument("--J2", type=float, default=0.0, dest="J2", help="Second coupling strength (J2) in the J1-J2 model")
    group.add_argument("--Jc", type=float, default=1.0, dest="Jc", help="Second coupling strength (Jc) in the CSL model")
    group.add_argument("--hx", type=float, default=-1.05, dest="hx", help="Longitudinal field strength (hx) in the non-integrable Ising model")
    group.add_argument("--hz", type=float, default=0.5, dest="hz", help="Transverse field strength (hz) in the non-integrable Ising model")

    group.add_argument("--signrule", action=argparse.BooleanOptionalAction, dest="sign_rule", help="Enable or disable sign rule")
    group.add_argument("--totalsz", type=lambda x: float(x), default=None, dest="totsz", help="Constrain total Sz to 0 or no constraint")
    group.add_argument("--pbc", default=False, action=argparse.BooleanOptionalAction, dest="pbc", help="Use periodic or open boundary conditions")
    group.add_argument("--obs_fast", default=False, action=argparse.BooleanOptionalAction, dest="obs_fast", help="Use fast or slow observable")

    # Variational state generic parameters
    group = parser.add_argument_group("variational state generic parameters")
    group.add_argument("--kraus_dim", type=int, default=2, dest="kraus_dim", help="Kraus Dimension")

    group.add_argument("--sym", action=argparse.BooleanOptionalAction, dest="sym", help="Use symmetric variational state or not")
    group.add_argument(
        "--dtype",
        type=str,
        default="float64",
        choices=["float32", "float64", "complex64", "complex128"],
        help="Data type of variational state parameters",
    )

    group.add_argument("--log_mode", action=argparse.BooleanOptionalAction, dest="log_mode", help="Use Log model or not")
    group.add_argument("--evaluate_mode", action=argparse.BooleanOptionalAction, dest="evaluate_mode", help="Activate evaluate mode or not")

    group.add_argument("--filename", type=str, default=None, dest="filename_loadfrom", help="Load variational state parameters from a file")
    parser.add_argument(
        "--start_from_identity",
        action=argparse.BooleanOptionalAction,
        dest="start_from_identity",
        help="Start from identity density matrix or not",
    )

    group.add_argument(
        "--cpu", default=True, action=argparse.BooleanOptionalAction, dest="cpu", help="Force CPU (default); --no-cpu lets JAX choose the backend"
    )
    group.add_argument("--chunk_size", type=int, default=None, dest="chunk_size", help="Chunk size for expectation-value computation (default: None)")
    group.add_argument(
        "--chunk_size_eval",
        type=int,
        default=None,
        dest="chunk_size_eval",
        help="Chunk size for expectation-value computation in the evaluation mode (default: None)",
    )
    group.add_argument("--chunk_size_grad", type=int, default=None, dest="chunk_size_grad", help="Chunk size for gradient computation (default: None)")
    group.add_argument(
        "--chunk_size_entropy", type=int, default=None, dest="chunk_size_entropy", help="Chunk size for entropy computation (default: None)"
    )
    group.add_argument(
        "--chunk_size_entropy_eval",
        type=int,
        default=None,
        dest="chunk_size_entropy_eval",
        help="Chunk size for entropy computation in the evaluation mode (default: None)",
    )

    # Variational state model parameters
    subparsers = parser.add_subparsers(help="Select a variational state model", dest="model", required=True)

    sp_epdo = subparsers.add_parser("EPDO", help="Parameters for Entangled Plaquette Density Operator (EPDO)")
    sp_epdo.add_argument("--width", type=int, default=3, dest="width", help="Width of the EPDO lattice")
    sp_epdo.add_argument("--stride", type=int, default=1, dest="stride", help="Stride length of the EPDO lattice")
    sp_epdo.add_argument("--dilation", type=int, default=1, dest="dilation", help="Dilation factor of the EPDO lattice")

    sp_ndm = subparsers.add_parser("NDM", help="Parameters for Neural Density Matrix (NDM)")
    sp_ndm.add_argument("--alpha_ndm", type=float, default=1.0, dest="alpha_ndm", help="Alpha parameter for NDM")
    sp_ndm.add_argument("--beta_ndm", type=float, default=1.0, dest="beta_ndm", help="Beta parameter for NDM")
    sp_ndm.add_argument("--vb", default=True, action=argparse.BooleanOptionalAction, dest="use_visible_bias", help="Enable visible bias in NDM")
    sp_ndm.add_argument("--hb", action=argparse.BooleanOptionalAction, dest="use_hidden_bias", help="Enable hidden bias in NDM")
    sp_ndm.add_argument("--ab", action=argparse.BooleanOptionalAction, dest="use_ancilla_bias", help="Enable ancilla bias in NDM")
    sp_ndm.add_argument(
        "--alpha_ndm_load_from", type=float, default=None, dest="alpha_ndm_load_from", help="Load alpha parameter for NDM from previous run"
    )
    sp_ndm.add_argument(
        "--beta_ndm_load_from", type=float, default=None, dest="beta_ndm_load_from", help="Load beta parameter for NDM from previous run"
    )

    sp_mpdo = subparsers.add_parser("MPDO", help="Parameters for Matrix Product Density Operator (MPDO)")
    sp_mpdo.add_argument("--bond_dim_mpdo", type=int, default=4, dest="bond_dim_mpdo", help="Bond dimension for MPDO")
    sp_mpdo.add_argument(
        "--bond_dim_mpdo_load_from", type=int, default=None, dest="bond_dim_mpdo_load_from", help="Load bond dimension for MPDO from previous run"
    )

    sp_sbdo = subparsers.add_parser(
        "LiftedSBDO", help="Parameters for Lines String Bond Density Operator (SBDO) implemented with lifted transformations"
    )
    sp_sbdo.add_argument("--bond_dim_liftedsbdo", type=int, default=4, dest="bond_dim_liftedsbdo", help="Bond dimension for LinesSBDO")
    sp_sbdo.add_argument(
        "--bond_dim_liftedsbdo_load_from",
        type=int,
        default=None,
        dest="bond_dim_liftedsbdo_load_from",
        help="Load bond dimension for LinesSBDO from previous run",
    )

    sp_snakesbdo = subparsers.add_parser("SnakeSBDO", help="Parameters for Snake String Bond Density Operator (SnakeSBDO)")
    sp_snakesbdo.add_argument("--bond_dim_snakesbdo", type=int, default=4, dest="bond_dim_snakesbdo", help="Bond dimension for SnakeSBDO")
    sp_snakesbdo.add_argument("--num_strings_snakesbdo", type=int, default=2, dest="num_strings_snakesbdo", help="Number of strings in SnakeSBDO")
    sp_snakesbdo.add_argument(
        "--bond_dim_snakesbdo_load_from",
        type=int,
        default=None,
        dest="bond_dim_snakesbdo_load_from",
        help="Load bond dimension for SnakeSBDO from previous run",
    )
    sp_snakesbdo.add_argument(
        "--num_snakes_snakesbdo_load_from",
        type=int,
        default=None,
        dest="num_snakes_snakesbdo_load_from",
        help="Load number of snakes for SnakeSBDO from previous run",
    )

    sp_diagsbdo = subparsers.add_parser("DiagSBDO", help="Parameters for Diagonal String Bond Density Operator (DiagSBDO)")
    sp_diagsbdo.add_argument("--bond_dim_diagsbdo", type=int, default=4, dest="bond_dim_diagsbdo", help="Bond dimension for DiagSBDO")
    sp_diagsbdo.add_argument("--num_strings_diagsbdo", type=int, default=2, dest="num_strings_diagsbdo", help="Number of strings in DiagSBDO")
    sp_diagsbdo.add_argument(
        "--bond_dim_diagsbdo_load_from",
        type=int,
        default=None,
        dest="bond_dim_diagsbdo_load_from",
        help="Load bond dimension for DiagSBDO from previous run",
    )
    sp_diagsbdo.add_argument(
        "--num_strings_diagsbdo_load_from",
        type=int,
        default=None,
        dest="num_strings_diagsbdo_load_from",
        help="Load number of strings for DiagSBDO from previous run",
    )

    sp_pepdo = subparsers.add_parser("PEPDO", help="Parameters for Projected Entangled Pair Density Operator (PEPDO)")
    sp_pepdo.add_argument("--bond_dim_pepdo", type=int, default=2, dest="bond_dim_pepdo", help="Bond dimension for PEPDO")
    sp_pepdo.add_argument("--bond_dim_pepdo_load_from", type=int, default=None, dest="bond_dim_pepdo_load_from", help="Load bond dimension for PEPDO")
    sp_pepdo.add_argument("--c_pepdo", type=int, default=2, dest="c_pepdo", help="PEPDO c parameter for truncation")

    sp_pepdoExact = subparsers.add_parser("PEPDOExact", help="Parameters for Projected Entangled Pair Density Operator (PEPDO)")
    sp_pepdoExact.add_argument("--bond_dim_pepdo_exact", type=int, default=2, dest="bond_dim_pepdo_exact", help="Bond dimension for PEPDO")
    sp_pepdoExact.add_argument(
        "--bond_dim_pepdo_exact_load_from",
        type=int,
        default=None,
        dest="bond_dim_pepdo_exact_load_from",
        help="Load bond dimension for PEPDO",
    )

    # Mode parameters
    group_mode = parser.add_mutually_exclusive_group(required=True)
    group_mode.add_argument("--energy_mode", action="store_true", dest="energy_mode", help="Activate energy mode")
    group_mode.add_argument("--entropy_mode", action="store_true", dest="entropy_mode", help="Activate entropy mode")
    group_mode.add_argument("--beta_mode", action="store_true", dest="beta_mode", help="Activate beta mode")
    group_mode.add_argument("--lamda_mode", action="store_true", dest="lamda_mode", help="Activate lamda mode")
    # group_mode.add_argument("--evaluate_mode", action="store_true", dest="evaluate_mode", help="Activate evaluate mode")

    group = parser.add_argument_group("choose from modes: energy, entropy, freeEnergy(Beta), freeEnergy(Lamda)")

    # entropy mode
    group.add_argument("--monitor_entropy", action=argparse.BooleanOptionalAction, dest="monitor_entropy", help="Monitor entropy only")

    # beta mode
    group.add_argument("--ten_beta", type=float, default=-1, dest="tenbeta", help="10 times beta (inverse temperature)")
    group.add_argument("--hundred_beta", type=float, default=-1, dest="hundredbeta", help="100 times beta (1/temperature)")
    group.add_argument("--ten_beta_previous", type=float, default=0, dest="tenbeta_previous", help="10 times beta (1/temperature)")
    group.add_argument("--hundred_beta_previous", type=float, default=0, dest="hundredbeta_previous", help="100 times beta (1/temperature)")
    group.add_argument("--beta_step", type=float, default=0, dest="tenbeta_max", help="10 times beta (1/temperature)")
    group.add_argument("--ten_beta_min", type=float, default=0, dest="tenbeta_min", help="10 times beta (1/temperature)")
    group.add_argument("--ten_beta_max", type=float, default=-1, dest="tenbeta_max", help="10 times beta (1/temperature)")
    group.add_argument("--hundred_beta_min", type=float, default=0, dest="hundredbeta_min", help="100 times beta (1/temperature)")
    group.add_argument("--hundred_beta_max", type=float, default=-1, dest="hundredbeta_max", help="100 times beta (1/temperature)")
    group.add_argument("--monitor_freeenergy", action=argparse.BooleanOptionalAction, dest="monitor_free_energy", help="Monitor free energy")

    # lamda mode
    group.add_argument("--lamda", type=float, default=1001, dest="lamda", help="Lagrange multiplier value")
    group.add_argument(
        "--energy_density", type=float, default=5, dest="energy",
        help="Legacy negative total target energy, used only if --ten_energy_density <= 0.",
    )
    group.add_argument(
        "--ten_energy_density", type=float, default=5, dest="ten_energy_density",
        help="For positive x set E_target = -x*N/10. Otherwise use --energy_density.",
    )
    group.add_argument(
        "--monitor_finite_energy",
        default=False,
        action=argparse.BooleanOptionalAction,
        dest="monitor_finite_energy",
        help="Monitor finite energy",
    )

    # Sampler parameters
    group = parser.add_argument_group("sampler parameters")
    group.add_argument("--nsamples", type=int, default=4096, dest="n_samples", help="Number of samples to be used in the sampler")
    group.add_argument("--nsamples_diag", type=int, default=2048, dest="n_samples_diag", help="Number of diagonal samples to be used in the sampler")
    group.add_argument("--nsamples_eval", type=int, default=4096, dest="n_samples_eval", help="Number of samples to be used in the evaluate mode")
    group.add_argument(
        "--nsamples_diag_eval", type=int, default=2048, dest="n_samples_diag_eval", help="Number of diagonal samples to be used in the evaluate mode"
    )
    group.add_argument("--nchains", type=int, default=32, dest="n_chains", help="Total number of Markov chains")
    group.add_argument("--nchains_diag", type=int, default=0, dest="n_chains_diag", help="Total number of Markov chains")
    group.add_argument(
        "--custom_sampler", action=argparse.BooleanOptionalAction, default=True, dest="custom_sampler", help="Use custom MetropolisLocal sampler"
    )
    group.add_argument(
        "--exchange_sampler", action=argparse.BooleanOptionalAction, default=False, dest="exchange_sampler", help="Use MetropolisExchange sampler"
    )
    group.add_argument(
        "--localpexchange_sampler",
        action=argparse.BooleanOptionalAction,
        default=False,
        dest="localpexchange_sampler",
        help="Use combined MetropolisLocal + MetropolisExchange sampler",
    )
    group.add_argument(
        "--ham_sampler",
        action=argparse.BooleanOptionalAction,
        default=False,
        dest="ham_sampler",
        help="Use MetropolisHamiltonian sampler (default: False)",
    )
    group.add_argument(
        "--ham_sampler_diag",
        action=argparse.BooleanOptionalAction,
        default=False,
        dest="ham_diagsampler",
        help="Use MetropolisHamiltonian diagonal sampler (default: False)",
    )
    group.add_argument("--exact_sampler", action=argparse.BooleanOptionalAction, default=False, dest="exact_sampler", help="Use Exact sampler")
    group.add_argument(
        "--twolocal_sampler_diag",
        action=argparse.BooleanOptionalAction,
        dest="twolocal_sampler_diag",
        help="Use two local diagonal sampler",
    )

    # Optimizer parameters
    group = parser.add_argument_group("optimizer parameters")
    group.add_argument("--lr", type=float, default=0.03, dest="lr", help="Learning rate for the optimizer (default: 0.03)")
    group.add_argument(
        "--lr_continue", type=float, default=0.0, dest="lr_continue", help="Learning rate for the optimizer when continuing (default: 0.0)"
    )
    group.add_argument("--niters", type=int, default=5, dest="niters", help="Number of optimization iterations (default: 5)")
    group.add_argument(
        "--niters_load_from", type=int, default=None, dest="niters_load_from", help="Number of optimization iterations to load from (default: 5)"
    )
    group.add_argument("--niters_continue", type=int, default=0, help="Number of iterations to continue the optimization (default: 0)")
    group.add_argument(
        "--decrease_lr",
        action=argparse.BooleanOptionalAction,
        dest="decrease_lr",
        help="Decrease the learning rate during optimization (default: True)",
    )
    group.add_argument(
        "--increase_samples", action=argparse.BooleanOptionalAction, dest="increase_samples", help="Increase the number of samples when continuing"
    )
    group.add_argument(
        "--use_sr",
        action=argparse.BooleanOptionalAction,
        dest="use_sr",
        help="Use stochastic reconfiguration preconditioner (default: True)",
    )
    group.add_argument(
        "--sgd",
        action=argparse.BooleanOptionalAction,
        dest="sgd",
        help="Use stochastic gradient descent optimizer (default: False)",
    )
    group.add_argument(
        "--diag_shift", type=float, default=0.01, dest="diag_shift", help="Diagonal shift value for stochastic reconfiguration (default: 0.01)"
    )
    group.add_argument("--diag_shift_continue", type=float, default=0.0, dest="diag_shift_continue", help="Diagonal shift value when continuing")
    group.add_argument(
        "--use_scheduler",
        action=argparse.BooleanOptionalAction,
        dest="use_scheduler",
        help="Use learning rate scheduler during optimization (default: False)",
    )

    return parser


def get_parser_pure():
    parser = argparse.ArgumentParser()
    # Hamiltonian parameters

    group = parser.add_argument_group("hamiltonian parameters")
    group.add_argument("--n", type=int, default=10, dest="N", help="Number of system sites (default: 10)")
    group.add_argument(
        "--problem",
        type=str,
        default="niIsing1D",
        dest="problem",
        choices=["niIsing1D", "Ising1D", "Ising2D", "Heis1D", "Heis2D", "J1J21D", "J1J22D", "XY1D", "XY2D", "CSL2D"],
        help="Hamiltonian problem type (default: niIsing1D)",
    )
    group.add_argument("--h", type=float, default=1.0, dest="h", help="Transverse field strength (h) in the Ising model")
    group.add_argument("--J", type=float, default=1.0, dest="J", help="Coupling strength (J) in the Ising model")
    group.add_argument("--J1", type=float, default=1.0, dest="J1", help="First coupling strength (J1) in the J1-J2 model")
    group.add_argument("--J2", type=float, default=0.0, dest="J2", help="Second coupling strength (J2) in the J1-J2 model")
    group.add_argument("--Jc", type=float, default=1.0, dest="Jc", help="Second coupling strength (Jc) in the CSL model")
    group.add_argument("--hx", type=float, default=-1.05, dest="hx", help="Longitudinal field strength (hx) in the non-integrable Ising model")
    group.add_argument("--hz", type=float, default=0.5, dest="hz", help="Transverse field strength (hz) in the non-integrable Ising model")

    group.add_argument("--signrule", action=argparse.BooleanOptionalAction, dest="sign_rule", help="Enable sign rule (default: False)")
    group.add_argument("--totalsz", type=lambda x: float(x), default=None, dest="totsz", help="Total Sz constraint (default: None)")
    group.add_argument("--pbc", action=argparse.BooleanOptionalAction, dest="pbc", help="Use periodic boundary conditions (default: False)")
    group.add_argument("--obs_fast", action=argparse.BooleanOptionalAction, dest="obs_fast", help="Use fast observable (default: False)")

    # Variational state parameters
    group = parser.add_argument_group("variational state generic parameters")
    group.add_argument("--sym", action=argparse.BooleanOptionalAction, dest="sym", help="Use symmetric variational state (default: False)")
    group.add_argument(
        "--dtype",
        type=str,
        default="float64",
        choices=["float32", "float64", "complex64", "complex128"],
        help="Variational state parameter data type (default: float64)",
    )
    group.add_argument("--log_mode", action=argparse.BooleanOptionalAction, dest="log_mode", help="Use Log model or not")
    group.add_argument("--evaluate_mode", action=argparse.BooleanOptionalAction, dest="evaluate_mode", help="Activate evaluate mode or not")
    group.add_argument("--filename", type=str, default=None, dest="filename_loadfrom", help="Load variational state from file (default: None)")

    group.add_argument("--chunk_size", type=int, default=None, dest="chunk_size", help="Chunk size for expectation value (default: None)")
    group.add_argument(
        "--chunk_size_eval",
        type=int,
        default=None,
        dest="chunk_size_eval",
        help="Chunk size for expectation value in the evaluation mode (default: None)",
    )
    group.add_argument(
        "--cpu", default=True, action=argparse.BooleanOptionalAction, dest="cpu", help="Force CPU (default); --no-cpu lets JAX choose the backend"
    )

    # Variational state model parameters
    subparsers = parser.add_subparsers(help="Specify the variational state model", dest="model", required=True)

    sp_eps = subparsers.add_parser("EPS", help="Entangled Plaquette States (EPS)")
    sp_eps.add_argument("--width", type=int, default=3, dest="width", help="EPS lattice width")
    sp_eps.add_argument("--stride", type=int, default=1, dest="stride", help="EPS lattice stride")
    sp_eps.add_argument("--dilation", type=int, default=1, dest="dilation", help="EPS lattice dilation")

    sp_rbm = subparsers.add_parser("RBM", help="Restricted Boltzmann Machine (RBM)")
    sp_rbm.add_argument("--alpha_rbm", type=float, default=1.0, dest="alpha_rbm", help="RBM alpha parameter")
    sp_rbm.add_argument("--vb", default=True, action=argparse.BooleanOptionalAction, dest="use_visible_bias", help="Enable visible bias in RBM")
    sp_rbm.add_argument("--hb", action=argparse.BooleanOptionalAction, dest="use_hidden_bias", help="Enable hidden bias in RBM")
    sp_rbm.add_argument(
        "--alpha_rbm_load_from", type=float, default=None, dest="alpha_rbm_load_from", help="Load RBM alpha parameter from previous run"
    )

    sp_mps = subparsers.add_parser("MPS", help="Matrix Product States (MPS)")
    sp_mps.add_argument("--bond_dim_mps", type=int, default=4, dest="bond_dim_mps", help="MPS bond dimension")
    sp_mps.add_argument(
        "--bond_dim_mps_load_from", type=int, default=None, dest="bond_dim_mps_load_from", help="Load MPS bond dimension from previous run"
    )

    sp_liftedsbs = subparsers.add_parser("LiftedSBS", help="Lines String-Bond States (SBS) implemented with lifted transformations")
    sp_liftedsbs.add_argument("--bond_dim_liftedsbs", type=int, default=4, dest="bond_dim_liftedsbs", help="LiftedSBS bond dimension")
    sp_liftedsbs.add_argument(
        "--bond_dim_liftedsbs_load_from",
        type=int,
        default=None,
        dest="bond_dim_liftedsbs_load_from",
        help="Load LiftedSBS bond dimension from previous run",
    )

    sp_snakesbs = subparsers.add_parser("SnakeSBS", help="Snake String-Bond States (SnakeSBS)")
    sp_snakesbs.add_argument("--bond_dim_snakesbs", type=int, default=4, dest="bond_dim_snakesbs", help="SnakeSBS bond dimension")
    sp_snakesbs.add_argument(
        "--bond_dim_snakesbs_load_from",
        type=int,
        default=None,
        dest="bond_dim_snakesbs_load_from",
        help="Load SnakeSBS bond dimension from previous run",
    )
    sp_snakesbs.add_argument("--num_strings_snakesbs", type=int, default=4, dest="num_strings_snakesbs", help="Number of strings in SnakeSBS")

    sp_diagsbs = subparsers.add_parser("DiagSBS", help="Diagonal String-Bond States (DiagSBS)")
    sp_diagsbs.add_argument("--bond_dim_diagsbs", type=int, default=4, dest="bond_dim_diagsbs", help="DiagSBS bond dimension")
    sp_diagsbs.add_argument("--num_strings_diagsbs", type=int, default=2, dest="num_strings_diagsbs", help="Number of strings in DiagSBS")
    sp_diagsbs.add_argument(
        "--bond_dim_diagsbs_load_from",
        type=int,
        default=None,
        dest="bond_dim_diagsbs_load_from",
        help="Load DiagSBS bond dimension from previous run",
    )
    sp_diagsbs.add_argument(
        "--num_strings_diagsbs_load_from",
        type=int,
        default=None,
        dest="num_strings_diagsbs_load_from",
        help="Load DiagSBS number of strings from previous run",
    )

    sp_peps = subparsers.add_parser("PEPS", help="Projected Entangled Pair States (PEPS)")
    sp_peps.add_argument("--bond_dim_peps", type=int, default=4, dest="bond_dim_peps", help="PEPS bond dimension")
    sp_peps.add_argument("--bond_dim_peps_load_from", type=int, default=None, dest="bond_dim_peps_load_from", help="Load PEPS bond dimension")
    sp_peps.add_argument("--c_peps", type=int, default=2, dest="c_peps", help="PEPS c parameter for truncation")

    sp_pepsExact = subparsers.add_parser("PEPSExact", help="Projected Entangled Pair States (PEPS)")
    sp_pepsExact.add_argument("--bond_dim_peps_exact", type=int, default=4, dest="bond_dim_peps_exact", help="PEPS bond dimension")
    sp_pepsExact.add_argument(
        "--bond_dim_peps_exact_load_from",
        type=int,
        default=None,
        dest="bond_dim_peps_exact_load_from",
        help="Load PEPS bond dimension",
    )

    # Sampler parameters
    group = parser.add_argument_group("sampler parameters")
    group.add_argument("--nsamples", type=int, default=4096, dest="n_samples", help="Number of samples for the sampler")
    group.add_argument("--nsamples_eval", type=int, default=4096, dest="n_samples_eval", help="Number of samples for the sampler")
    group.add_argument("--nchains", type=int, default=8, dest="n_chains", help="Total number of Markov chains")
    group.add_argument(
        "--local_sampler", default=True, action=argparse.BooleanOptionalAction, dest="local_sampler", help="Use MetropolisLocal sampler"
    )
    group.add_argument("--exchange_sampler", action=argparse.BooleanOptionalAction, dest="exchange_sampler", help="Use MetropolisExchange sampler")
    group.add_argument(
        "--local_exchange_sampler",
        action=argparse.BooleanOptionalAction,
        dest="local_exchange_sampler",
        help="Use combined customized MetropolisLocal + MetropolisExchange sampler",
    )
    # note local_exchange_sampler is not used
    group.add_argument("--ham_sampler", action=argparse.BooleanOptionalAction, dest="ham_sampler", help="Use MetropolisHamiltonian sampler")
    group.add_argument("--exact_sampler", action=argparse.BooleanOptionalAction, dest="exact_sampler", help="Use Exact sampler")
    group.add_argument(
        "--twolocal_diagsampler",
        action=argparse.BooleanOptionalAction,
        dest="twolocal_diagsampler",
        help="Use two local diagonal sampler",
    )

    # Optimizer parameters
    group = parser.add_argument_group("optimizer parameters")
    group.add_argument("--lr", type=float, default=0.03, dest="lr", help="Learning rate for the optimizer (default: 0.03)")
    group.add_argument(
        "--lr_continue", type=float, default=0.0, dest="lr_continue", help="Learning rate for the optimizer when continuing (default: 0.0)"
    )
    group.add_argument("--niters", type=int, default=5, dest="niters", help="Number of optimization iterations (default: 5)")
    group.add_argument(
        "--niters_load_from", type=int, default=None, dest="niters_load_from", help="number of iterations to be loaded from previous run"
    )
    group.add_argument("--niters_continue", type=int, default=0, help="Number of iterations to continue the optimization (default: 0)")
    group.add_argument(
        "--decrease_lr",
        action=argparse.BooleanOptionalAction,
        dest="decrease_lr",
        help="Decrease the learning rate during optimization (default: True)",
    )
    group.add_argument(
        "--increase_samples", action=argparse.BooleanOptionalAction, dest="increase_samples", help="Increase the number of samples when continuing"
    )
    group.add_argument(
        "--use_sr",
        action=argparse.BooleanOptionalAction,
        dest="use_sr",
        help="Use stochastic reconfiguration preconditioner (default: True)",
    )
    group.add_argument(
        "--sgd",
        default=False,
        action=argparse.BooleanOptionalAction,
        dest="sgd",
        help="Use stochastic gradient descent optimizer (default: False)",
    )
    group.add_argument(
        "--diag_shift", type=float, default=0.01, dest="diag_shift", help="Diagonal shift value for stochastic reconfiguration (default: 0.01)"
    )
    group.add_argument("--diag_shift_continue", type=float, default=0.0, dest="diag_shift_continue", help="Diagonal shift value when continuing")
    group.add_argument(
        "--use_scheduler",
        action=argparse.BooleanOptionalAction,
        dest="use_scheduler",
        help="Use learning rate scheduler during optimization (default: False)",
    )

    return parser


def lock_parser():
    global _parser_locked
    _parser_locked = True
