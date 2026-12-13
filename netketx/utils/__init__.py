"""Load I/O, plotting, legacy initializers and notebook helpers only on demand."""

from importlib import import_module

from .file_ops import ensure_dir, find_matching_file
from .misc import get_dtype, get_dtype_reverse, get_filename, get_ham_name
from .print import mpi_print
from .timer import report_time, report_time_notebook

_EXPORTS = {
    "eigenvalues": ("ground_state_energy",),
    "load_state": ("load_latest_variational_state",),
    "load_exact": (
        "load_data_from_matlab",
        "load_data_from_hdf5",
        "get_exact_groundstate",
        "load_ED_data",
        "load_itensors_data",
        "load_QMC_data",
    ),
    "hdf5_data": ("save_data_vqs_to_hdf5", "write_data_to_hdf5", "read_data_from_hdf5"),
    "param_init": (
        "traverse_dict",
        "create_iden_tensors_mixed",
        "create_iden_tensors_pure",
        "identity_initializer",
        "load_from_smaller_model_pure",
        "load_from_smaller_model_mixed",
    ),
    "holomorphic": ("is_probably_holomorphic",),
    "notebook": (
        "get_ham_notebook",
        "get_sampler_mixed_notebook",
        "get_sampler_pure_notebook",
        "generate_powers_of_2",
    ),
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


_MODULE = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = [
    "get_filename",
    "get_ham_name",
    "get_dtype",
    "get_dtype_reverse",
    "ensure_dir",
    "find_matching_file",
    "mpi_print",
    "report_time",
    "report_time_notebook",
    *(name for name, module in _MODULE.items() if not module.startswith("plot_")),
]


def __getattr__(name):
    if name not in _MODULE:
        raise AttributeError(name)
    value = getattr(import_module(f".{_MODULE[name]}", __name__), name)
    globals()[name] = value
    return value
