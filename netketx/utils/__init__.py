from .misc import get_filename, get_ham_name
from .misc import get_dtype, get_dtype_reverse

from .timer import report_time, report_time_notebook

from .eigenvalues import ground_state_energy

from .file_ops import ensure_dir, find_matching_file
from .load_state import load_latest_variational_state

from .load_exact import load_data_from_matlab, load_data_from_hdf5, get_exact_groundstate
from .load_exact import load_ED_data, load_itensors_data, load_QMC_data

from .hdf5_data import save_data_vqs_to_hdf5
from .hdf5_data import write_data_to_hdf5, read_data_from_hdf5

from .param_init import traverse_dict
from .param_init import create_iden_tensors_mixed, create_iden_tensors_pure
from .param_init import identity_initializer
from .param_init import load_from_smaller_model_pure, load_from_smaller_model_mixed

from .plot_logger import plot_logger_energy, plot_logger_renyi

from .plot_data import (
    dict_lists_to_dict_arrays,
    dict_tree_lists_to_dict_tree_arrays,
    dict_tree_arrays_to_dict_tree_means,
)
from .plot_data import append_dict_tree_values
from .plot_data import plot_data_vs_beta, plot_data_vs_beta_for_ansatzes
from .plot_data import plot_data_vs_energy
from .plot_data import get_data_for_all_beta_log, get_data_for_all_beta_eval


from .plot_opt import plot_optimization_mixed, plot_optimization_pure
from .plot_opt import plot_optimization_for_all_beta
from .plot_opt import plot_energy_optimization_for_ansatzes, plot_energy_error_optimization_for_ansatzes

from .plot_hdf5 import get_method_details
from .plot_hdf5 import plot_energy_vs_beta, plot_obs_vs_beta, plot_freeEnergy_and_entropy_vs_beta
from .plot_hdf5 import plot_obs_vs_energy, plot_entropy_vs_energy
from .plot_hdf5 import plot_energy_vs_beta_for_ansatzes, plot_obs_vs_beta_for_ansatzes
from .plot_hdf5 import plot_obs_vs_energy_for_ansatzes, plot_entropy_vs_energy_for_ansatzes
from .plot_hdf5 import plot_freeEnergy_and_entropy_vs_beta, plot_freeEnergy_and_entropy_vs_beta_for_ansatzes
from .plot_hdf5 import create_methods_comparison_plots, create_methods_comparison_plots_for_ansatzes


# from .plot_paper import plotPaper_freeEnergy_vs_beta_for_multiple_ansatzes2
from .plot_paper import plotPaper_freeEnergy_vs_beta_for_ansatzes, plotPaper_freeEnergy_vs_beta_for_multiple_ansatzes
from .plot_paper import plotPaper_freeEnergy_vs_energy_for_ansatzes, plotPaper_freeEnergy_vs_energy_for_multiple_ansatzes

from .plot_paper import plotPaper_freeEnergy_energy_entropy_vs_beta_for_ansatzes

from .plot_paper import plotPaper_obs_vs_beta_for_ansatzes, plotPaper_obs_vs_beta_for_multiple_ansatzes
from .plot_paper import plotPaper_obs_vs_energy_for_ansatzes, plotPaper_obs_vs_energy_for_multiple_ansatzes

from .holomorphic import is_probably_holomorphic

from .notebook import get_ham_notebook, get_sampler_mixed_notebook, get_sampler_pure_notebook
from .notebook import generate_powers_of_2

from .print import mpi_print

from netket.utils import _hide_submodules

_hide_submodules(__name__)
