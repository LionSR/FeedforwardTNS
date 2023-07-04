import numpy as np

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


def plot_optimization_pure(data, N, ma_name_short=None, Egs_exact=None, Ngs_exact=None, title_str="", filename_saveto=None):
    fig, axs = plt.subplots(3, 2, figsize=(10, 11))
    fig.suptitle(title_str)
    alpha = 0.7

    if isinstance(data["Energy"]["Mean"], dict):
        data_specs = [
            (0, 0, data["Energy"]["iters"], np.array(data["Energy"]["Mean"]["real"]) / N),
            (0, 1, data["corrxx"]["iters"], data["corrxx"]["Mean"]["real"] / N),
            # (0, 1, data["corryy"]["iters"], data["corryy"]["Mean"]["real"] / N),
            (0, 1, data["corrzz"]["iters"], data["corrzz"]["Mean"]["real"] / N),
            (1, 1, data["mx_tot"]["iters"], data["mx_tot"]["Mean"]["real"] / N),
            # (1, 1, data["my_tot"]["iters"], data["my_tot"]["Mean"]["real"] / N),
            (1, 1, data["mz_tot"]["iters"], np.array(data["mz_tot"]["Mean"]["real"]) / N),
            (1, 0, data["mx_tot_sign"]["iters"], data["mx_tot_sign"]["Mean"]["real"] / N),
            # (1, 0, data["my_tot_sign"]["iters"], data["my_tot_sign"]["Mean"]["real"] / N),
            (1, 0, data["mz_tot_sign"]["iters"], data["mz_tot_sign"]["Mean"]["real"] / N),
            (2, 0, data["Energy"]["iters"], data["Energy"]["R_hat"]),
            (2, 1, data["acceptance"]["iters"], data["acceptance"]["value"]),
        ]
    else:
        data_specs = [
            (0, 0, data["Energy"]["iters"], np.array(data["Energy"]["Mean"]) / N),
            (0, 1, data["corrxx"]["iters"], data["corrxx"]["Mean"] / N),
            # (0, 1, data["corryy"]["iters"], data["corryy"]["Mean"] / N),
            (0, 1, data["corrzz"]["iters"], data["corrzz"]["Mean"] / N),
            (1, 1, data["mx_tot"]["iters"], data["mx_tot"]["Mean"] / N),
            # (1, 1, data["my_tot"]["iters"], data["my_tot"]["Mean"] / N),
            (1, 1, data["mz_tot"]["iters"], np.array(data["mz_tot"]["Mean"]) / N),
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

    if filename_saveto:
        ensure_dir(f"Figs/{filename_saveto}.pdf")
        fig.savefig(f"Figs/{filename_saveto}.pdf")


def plot_optimization_mixed(data, N, title_str="", filename_saveto=None):
    alpha = 0.7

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
        fig, axs = plt.subplots(3, 2, figsize=(10, 11))
    else:
        fig, axs = plt.subplots(2, 2, figsize=(10, 7.5), squeeze=False)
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
    if filename_saveto:
        ensure_dir(f"Figs/{filename_saveto}.pdf")
        fig.savefig(f"Figs/{filename_saveto}.pdf")


def plot_optimization_invT_all(N, invT_list, ham_name, ma_name, sa_name, op_name, dirName="Data"):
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

        filename = f"Ham{ham_name}_Mode{task_name}_Model{ma_name}_Sampler{sa_name}_Optimizer{op_name}"
        full_filename = find_matching_file(dirName, filename, ".log")
        # full_filename = os.path.join(dirName, filename + ".log")
        print(full_filename)
        try:
            data = json.load(open(full_filename))
            data = dict_tree_lists_to_dict_tree_arrays(data)
            title_str = f"{ham_name}, {task_name}\n {ma_name}"
            print(multiplier)
            file_name_without_ext = os.path.splitext(os.path.basename(full_filename))[0]
            plot_optimization_mixed(data, N, title_str, file_name_without_ext)
            # nkx.utils.plot_optimization_mixed(data, N, title_str, filename)
        except Exception as e:
            print(f"Error processing {multiplier}: {e}")
