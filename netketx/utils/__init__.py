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

# Plot modules import matplotlib and set plotting defaults. Keep them out of VMC.
_PLOTS = {
    "plot_logger": (
        "plot_logger_energy",
        "plot_logger_renyi",
    ),
    "plot_data": (
        "dict_lists_to_dict_arrays",
        "dict_tree_lists_to_dict_tree_arrays",
        "dict_tree_arrays_to_dict_tree_means",
        "append_dict_tree_values",
        "plot_data_vs_beta",
        "plot_data_vs_beta_for_ansatzes",
        "plot_data_vs_energy",
        "get_data_for_all_beta_log",
        "get_data_for_all_beta_eval",
    ),
    "plot_opt": (
        "plot_optimization_mixed",
        "plot_optimization_pure",
        "plot_optimization_for_all_beta",
        "plot_energy_optimization_for_ansatzes",
    ),
    "plot_hdf5": (
        "get_method_details",
        "plot_energy_vs_beta",
        "plot_obs_vs_beta",
        "plot_freeEnergy_and_entropy_vs_beta",
        "plot_obs_vs_energy",
        "plot_entropy_vs_energy",
        "plot_energy_vs_beta_for_ansatzes",
        "plot_obs_vs_beta_for_ansatzes",
        "plot_obs_vs_energy_for_ansatzes",
        "plot_entropy_vs_energy_for_ansatzes",
        "plot_freeEnergy_and_entropy_vs_beta_for_ansatzes",
        "create_methods_comparison_plots",
        "create_methods_comparison_plots_for_ansatzes",
    ),
}


def __getattr__(name):
    from importlib import import_module
    for module, names in _PLOTS.items():
        if name in names:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)


from .holomorphic import is_probably_holomorphic

from .notebook import get_ham_notebook, get_sampler_mixed_notebook, get_sampler_pure_notebook
from .notebook import generate_powers_of_2

from .print import mpi_print

from netket.utils import _hide_submodules

_hide_submodules(__name__)
