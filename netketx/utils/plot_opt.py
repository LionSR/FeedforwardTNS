import numpy as np

from .misc import get_filename
from .file_ops import ensure_dir, find_matching_file
from .plot_data import dict_tree_lists_to_dict_tree_arrays, dict_tree_arrays_to_dict_tree_means

import matplotlib.pyplot as plt
import matplotlib.cm as cm

import json
import os
import math

plt.rcParams.update(
    {
        "savefig.dpi": 300,
        "figure.dpi": 300,
        "font.size": 12,
        "legend.fontsize": 9,
        "font.family": "serif",
        "lines.markersize": 4,
    }
)
alpha = 0.7

FIG_SIZE_22 = (10, 7.5)
FIG_SIZE_32 = (10, 11)


def plot_optimization_pure(data, N, ma_name_short=None, Egs_exact=None, Ngs_exact=None, title_str="", filename=None, dir_name="Data"):
    fig, axs = plt.subplots(3, 2, figsize=FIG_SIZE_32)
    fig.suptitle(title_str)

    if isinstance(data["Energy"]["Mean"], dict):
        data_specs = [
            (0, 0, data["Energy"]["iters"], data["Energy"]["Mean"]["real"] / N),
            (0, 1, data["corrxx"]["iters"], data["corrxx"]["Mean"]["real"] / N),
            # (0, 1, data["corryy"]["iters"], data["corryy"]["Mean"]["real"]) / N),
            (0, 1, data["corrzz"]["iters"], data["corrzz"]["Mean"]["real"] / N),
            (1, 1, data["mx_tot"]["iters"], data["mx_tot"]["Mean"]["real"] / N),
            # (1, 1, data["my_tot"]["iters"], data["my_tot"]["Mean"]["real"] / N),
            (1, 1, data["mz_tot"]["iters"], data["mz_tot"]["Mean"]["real"] / N),
            (1, 0, data["mx_tot_sign"]["iters"], data["mx_tot_sign"]["Mean"]["real"] / N),
            # (1, 0, data["my_tot_sign"]["iters"], data["my_tot_sign"]["Mean"]["real"] / N),
            (1, 0, data["mz_tot_sign"]["iters"], data["mz_tot_sign"]["Mean"]["real"] / N),
            (2, 0, data["Energy"]["iters"], data["Energy"]["R_hat"]),
            (2, 1, data["acceptance"]["iters"], data["acceptance"]["value"]),
        ]
    else:
        data_specs = [
            (0, 0, data["Energy"]["iters"], data["Energy"]["Mean"] / N),
            (0, 1, data["corrxx"]["iters"], data["corrxx"]["Mean"] / N),
            # (0, 1, data["corryy"]["iters"], data["corryy"]["Mean"] / N),
            (0, 1, data["corrzz"]["iters"], data["corrzz"]["Mean"] / N),
            (1, 1, data["mx_tot"]["iters"], data["mx_tot"]["Mean"] / N),
            # (1, 1, data["my_tot"]["iters"], data["my_tot"]["Mean"] / N),
            (1, 1, data["mz_tot"]["iters"], data["mz_tot"]["Mean"] / N),
            (1, 0, data["mx_tot_sign"]["iters"], data["mx_tot_sign"]["Mean"] / N),
            # (1, 0, data["my_tot_sign"]["iters"], data["my_tot_sign"]["Mean"] / N),
            (1, 0, data["mz_tot_sign"]["iters"], data["mz_tot_sign"]["Mean"] / N),
            (2, 0, data["Energy"]["iters"], data["Energy"]["R_hat"]),
            (2, 1, data["acceptance"]["iters"], data["acceptance"]["value"]),
        ]

    format_specs = [
        (0, 0, "blue", r"$\langle H \rangle/N$", ma_name_short),
        (0, 1, "orange", r"Observables", "$\\langle \sigma_x^i \sigma_x^j\\rangle/N$"),
        # (0, 1, "green", None, "$\\langle \sigma_y^i \sigma_y^j\\rangle/N$"),
        (0, 1, "purple", None, "$\\langle \sigma_z^i \sigma_z^j\\rangle/N$"),
        (1, 1, "orange", r"Observables", "$\\langle \sigma_x^i \\rangle/N$"),
        # (1, 1, "green", None, "$\\langle \sigma_y^i \\rangle/N$"),
        (1, 1, "purple", None, "$\\langle \sigma_z^i \\rangle/N$"),
        (1, 0, "orange", r"Observables", "$\\langle \sigma_x^i(-1)^i \\rangle/N$"),
        # (1, 0, "green", None, "$\\langle \sigma_y^i(-1)^i \\rangle/N$"),
        (1, 0, "purple", None, "$\\langle \sigma_z^i(-1)^i \\rangle/N$"),
        (2, 0, "grey", r"$R_{hat}$", None),
        (2, 1, "red", r"Acceptance ratios", "$\|\\psi_s\|^2$"),
    ]

    for (row, col, x, y), (_, _, color, ylabel, label) in zip(data_specs, format_specs):
        ax = axs[row, col]
        ax.plot(x, y, color=color, alpha=alpha, label=label)

        if ylabel:
            ax.set_ylabel(ylabel)
        if label:
            ax.legend(loc="best")
        ax.set_xlabel("Iterations")

    if Egs_exact:
        ax = axs[0, 0]
        ax.axhline(
            y=Egs_exact / Ngs_exact,
            xmin=0,
            xmax=data["Energy"]["iters"][-1],
            linewidth=2,
            color="black",
            label=f"GS($N$={Ngs_exact})",
        )

    fig.tight_layout()

    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_optimization_mixed(data, N, title_str="", filename=None, dir_name="Data"):
    has_free_energy = "FreeEnergy" in data
    has_entropy = "Entropy" in data

    try:
        data_specs = [
            (1, 0, data["Energy"]["iters"], data["Energy"]["Mean"]["real"] / N),
            (1, 1, data["mx_tot"]["iters"], data["mx_tot"]["Mean"]["real"] / N),
            (1, 1, data["mz_tot"]["iters"], data["mz_tot"]["Mean"]["real"] / N),
            (0, 1, data["acceptance"]["iters"], data["acceptance"]["value"]),
            (0, 1, data["acceptance_diag"]["iters"], data["acceptance_diag"]["value"]),
        ]
    except:
        data_specs = [
            (1, 0, data["Energy"]["iters"], data["Energy"]["Mean"] / N),
            (1, 1, data["mx_tot"]["iters"], data["mx_tot"]["Mean"] / N),
            (1, 1, data["mz_tot"]["iters"], data["mz_tot"]["Mean"] / N),
            (0, 1, data["acceptance"]["iters"], data["acceptance"]["value"]),
            (0, 1, data["acceptance_diag"]["iters"], data["acceptance_diag"]["value"]),
        ]

    format_specs = [
        (1, 0, "blue", r"$\langle H \rangle/N$", None),
        (1, 1, "red", r"Observables", "$m_x/N$"),
        (1, 1, "green", r"Observables", "$m_z/N$"),
        (0, 1, "purple", r"Acceptance ratios", "$\\rho_{ss'}$"),
        (0, 1, "brown", r"Acceptance ratios", "$\\rho_s$"),
    ]

    if has_free_energy:
        data_specs.extend([(2, 0, data["FreeEnergy"]["iters"], data["FreeEnergy"]["value"] / N)])
        format_specs.extend([(2, 0, "black", r"$\beta F(\rho)/N$", None)])
    if has_entropy:
        data_specs.extend([(2, 1, data["Entropy"]["iters"], data["Entropy"]["Mean"] / N)])
        format_specs.extend([(2, 1, "orange", r"$S(\rho)/N$", None)])

    if has_free_energy and has_entropy:
        fig, axs = plt.subplots(3, 2, figsize=FIG_SIZE_32)
    else:
        fig, axs = plt.subplots(2, 2, figsize=FIG_SIZE_22, squeeze=False)
    if title_str:
        fig.suptitle(title_str)

    for data_spec, (_, _, color, ylabel, label) in zip(data_specs, format_specs):
        if data_spec:
            (row, col, x, y) = data_spec
            ax = axs[row, col]
            ax.plot(x, y, color=color, alpha=alpha, label=label)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Iterations")
            if label:
                ax.legend(loc="best")

    # Process the specific case for the subplot at position (1, 1) separately
    ax = axs[0, 0]
    ax.plot(data["Energy"]["iters"], data["Energy"]["R_hat"], color="grey", marker="s", markersize=1, alpha=alpha, linestyle="None", label=None)
    ax.set_ylabel(r"$R_{hat}$")
    ax.set_xlabel("Iterations")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_optimization_for_all_beta(N, invT_list, ham_name, ma_name, sa_name, op_name, dir_name="Data"):
    multiplier = invT_list[0]
    hundred_beta = False
    ten_beta = False
    if math.isclose(multiplier % 0.01, 0, rel_tol=1e-9, abs_tol=1e-9):
        hundred_beta = True
    if math.isclose(multiplier % 0.1, 0, rel_tol=1e-9, abs_tol=1e-9):
        ten_beta = True

    for ind in range(len(invT_list)):
        multiplier = invT_list[ind]
        if hundred_beta and not ten_beta:
            task_name = f"BETA{multiplier:.2f}"
        else:
            task_name = f"BETA{multiplier:.1f}"

        filename = get_filename(ham_name, task_name, ma_name, sa_name, op_name)
        full_filename_matched, filename_matched = find_matching_file(dir_name, filename, ".log")
        # full_filename = os.path.join(dir_name, filename + ".log")
        print(filename_matched)
        if full_filename_matched:
            try:
                data = json.load(open(full_filename_matched))
            except:
                print(f"Error loading file {filename_matched}")
                continue
            data = dict_tree_lists_to_dict_tree_arrays(data)
            title_str = f"{ham_name}, {task_name}\n {ma_name}"
            plot_optimization_mixed(data, N, title_str, filename_matched)
        else:
            print(f"File {filename} not found")


def plot_energy_optimization_for_all_models(
    data_vqs_list, label_list, N=None, title=None, Egs_exact=None, filename=None, ylim=None, E_ref=None, label_ref=None, dir_name="Data_Beta"
):
    # Ensure both data_vqs_list and label_list are lists or tuples
    data_vqs_list = data_vqs_list if isinstance(data_vqs_list, (list, tuple)) else [data_vqs_list]
    label_list = label_list if isinstance(label_list, (list, tuple)) else [label_list]

    fig, ax = plt.subplots()
    if title:
        ax.set_title(title)

    for data, data_name in zip(data_vqs_list, label_list):
        data = dict_tree_lists_to_dict_tree_arrays(data)
        energy = data["Energy"]

        if isinstance(energy["Mean"], dict):
            if "real" not in energy["Mean"]:
                y = energy["Mean"]
            else:
                y = energy["Mean"]["real"]
        else:
            y = energy["Mean"]

        # y = y - Egs_exact if Egs_exact is not None else y
        yerr = energy["Sigma"]

        if N:
            y /= N
            yerr /= N

        ax.errorbar(energy["iters"], y, yerr=yerr, label=data_name)

    if Egs_exact is not None:
        ax.axhline(y=Egs_exact / (N if N else 1), xmin=0, xmax=energy["iters"][-1], linewidth=2, color="k", label="Exact GS")

    if E_ref is not None and label_ref:
        ax.axhline(y=E_ref / (N if N else 1), xmin=0, xmax=energy["iters"][-1], linewidth=2, color="grey", linestyle="-", label=label_ref)

    if ylim:
        ax.set_ylim(ylim)

    ax.set_xlabel("Iterations")
    ax.set_ylabel("Energy Density" if N else "Energy")
    ax.legend(frameon=False)

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_energy_error_optimization_for_all_models(
    data_vqs_list, label_list, N=None, title=None, Egs_exact=None, filename=None, ylim=None, dir_name="Data_Beta"
):
    """
    Plot the energy or energy density of data.
    """

    # Ensure both data_vqs_list and label_list are lists or tuples
    data_vqs_list = data_vqs_list if isinstance(data_vqs_list, (list, tuple)) else [data_vqs_list]
    label_list = label_list if isinstance(label_list, (list, tuple)) else [label_list]

    fig, ax = plt.subplots()
    if title:
        ax.set_title(title)

    for data, data_name in zip(data_vqs_list, label_list):
        data = dict_tree_lists_to_dict_tree_arrays(data)
        energy = data["Energy"]

        if isinstance(energy["Mean"], dict):
            if "real" not in energy["Mean"]:
                y = energy["Mean"]
            else:
                y = energy["Mean"]["real"]
        else:
            y = energy["Mean"]

        y = y - Egs_exact if Egs_exact is not None else y

        yerr = energy["Sigma"]

        if N:
            y /= N
            yerr /= N

        ax.errorbar(energy["iters"], y, yerr=yerr, label=data_name)

    ax.set_yscale("log")
    if ylim:
        ax.set_ylim(ylim)

    ax.set_xlabel("Iterations")
    ax.set_ylabel("$(E-E_{gs})/N$" if N else "$(E-E_{gs})$")
    ax.legend(frameon=False)

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")
