import json
from copy import deepcopy
from math import isclose
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

from .file_ops import ensure_dir, find_matching_file
from .hdf5_data import read_data_from_hdf5
from .misc import get_filename

markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

FIG_SIZE_11 = (5, 4.25)
FIG_SIZE_12 = (10, 4.25)
FIG_SIZE_22 = (10, 7.5)


def dict_lists_to_dict_arrays(dict_lists):
    dict_arrays = {}
    for key, value in dict_lists.items():
        dict_arrays[key] = np.array(value)
    return dict_arrays


def dict_tree_lists_to_dict_tree_arrays(dict_tree_lists):
    dict_tree_arrays = {}
    for key, value in dict_tree_lists.items():
        if isinstance(value, dict):
            # If the value is a dictionary, recursively convert it to a dictionary of numpy arrays
            dict_tree_arrays[key] = dict_tree_lists_to_dict_tree_arrays(value)
        else:
            # If the value is not a dictionary, convert it to a numpy array
            dict_tree_arrays[key] = np.array(value, dtype=np.float64)
    return dict_tree_arrays


def dict_tree_arrays_to_dict_tree_means(dict_tree_arrays, k):
    dict_tree_means = {}
    for key, value in dict_tree_arrays.items():
        if isinstance(value, dict):
            # If the value is a dictionary, recursively convert it to a dictionary of means
            dict_tree_means[key] = dict_tree_arrays_to_dict_tree_means(value, k)
        elif key != "iters":
            # If the value is not a dictionary, calculate the mean of the last k elements
            dict_tree_means[key] = np.mean(value[-k:])
    return dict_tree_means


def append_dict_tree_values(main_dict_tree, append_dict_tree):
    for key, value in append_dict_tree.items():
        if key in main_dict_tree:
            # If the key is already in the main dictionary tree, append the value
            if isinstance(value, dict):
                # If the value is a dictionary, recursively append the values
                append_dict_tree_values(main_dict_tree[key], value)
            else:
                # If the value is not a dictionary, append it to the main dictionary tree
                main_dict_tree[key] = np.array(main_dict_tree[key])
                main_dict_tree[key] = np.append(main_dict_tree[key], value)
        else:
            # If the key is not in the main dictionary tree, add it and its value
            main_dict_tree[key] = deepcopy(value)


def get_data_for_all_beta_log(
    invT_list, ma_name_short, N, ham_name, ma_name, sa_name, op_name, dir_name="Data"
):
    data_vqs = {"name": ma_name_short, "N": N, "beta": []}

    multiplier = invT_list[0]
    hundred_beta = False
    ten_beta = False
    if isclose(multiplier % 0.01, 0, rel_tol=1e-9, abs_tol=1e-9):
        hundred_beta = True
    if isclose(multiplier % 0.1, 0, rel_tol=1e-9, abs_tol=1e-9):
        ten_beta = True

    for ind in range(len(invT_list)):
        multiplier = invT_list[ind]
        if hundred_beta and not ten_beta:
            task_name = f"BETA{multiplier:.2f}"
        else:
            task_name = f"BETA{multiplier:.1f}"

        filename = get_filename(ham_name, task_name, ma_name, sa_name, op_name)
        full_filename_matched, filename_matched = find_matching_file(
            dir_name, filename, ".log"
        )
        if full_filename_matched is not None:
            print(filename_matched)
            try:
                data = json.loads(Path(full_filename_matched).read_text())
            except FileNotFoundError, json.JSONDecodeError:
                print(f"Error loading file {filename_matched}")
                continue
            data = dict_tree_lists_to_dict_tree_arrays(data)
            data_mean = dict_tree_arrays_to_dict_tree_means(data, k=50)
            append_dict_tree_values(data_vqs, data_mean)
            data_vqs["beta"].append(invT_list[ind])
        else:
            print(f"File {filename} not found")
    return data_vqs


def get_data_for_all_beta_eval(
    invT_list, ma_name_short, N, ham_name, ma_name, sa_name, op_name, dir_name="Data"
):
    data_vqs = {"name": ma_name_short, "N": N, "beta": []}

    multiplier = invT_list[0]
    hundred_beta = False
    ten_beta = False
    if isclose(multiplier % 0.01, 0, rel_tol=1e-9, abs_tol=1e-9):
        hundred_beta = True
    if isclose(multiplier % 0.1, 0, rel_tol=1e-9, abs_tol=1e-9):
        ten_beta = True

    for ind in range(len(invT_list)):
        multiplier = invT_list[ind]
        if hundred_beta and not ten_beta:
            task_name = f"BETA{multiplier:.2f}"
        else:
            task_name = f"BETA{multiplier:.1f}"

        filename = get_filename(ham_name, task_name, ma_name, sa_name, op_name)
        full_filename_matched, filename_matched = find_matching_file(
            dir_name, filename, ".h5"
        )
        if full_filename_matched is not None:
            print(filename_matched)
            data, _attrs = read_data_from_hdf5(filename_matched)
            append_dict_tree_values(data_vqs, data)
            data_vqs["beta"].append(invT_list[ind])
        else:
            print(f"File {filename} not found")
    return data_vqs


def plot_data_vs_beta(
    data_vqs,
    data_ref,
    Egs_exact,
    title_str=None,
    filename=None,
    dir_name="DataLog_Beta",
):
    if data_vqs is None or len(data_vqs["beta"]) == 0:
        print("No data to plot")
        return

    N = int(data_vqs["N"])
    N_exact = int(data_ref["N"])
    vqs_name = data_vqs["name"]

    has_free_energy = "FreeEnergy" in data_vqs
    has_entropy = "Entropy" in data_vqs

    if has_free_energy or has_entropy:
        fig, axs = plt.subplots(2, 2, figsize=FIG_SIZE_22)
    else:
        fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=False)

    fig.suptitle(f"{title_str}")
    y_labels = {
        (0, 0): r"$\langle H \rangle/N$",
        (0, 1): r"$\langle O \rangle/N$",
        (1, 0): r"$\beta F(\rho)/N$",
        (1, 1): r"$S(\rho)/N$",
    }
    x_labels = [r"$\beta_R$"] * 4

    try:
        vqs_specs = [
            (
                0,
                0,
                data_vqs["Energy"]["Mean"]["real"] / N,
                data_vqs["Energy"]["Sigma"] / N,
                cm.Blues,
            ),
            (
                0,
                1,
                data_vqs["mx_tot"]["Mean"]["real"] / N,
                data_vqs["mx_tot"]["Sigma"] / N,
                cm.Reds,
            ),
            (
                0,
                1,
                data_vqs["mz_tot"]["Mean"]["real"] / N,
                data_vqs["mz_tot"]["Sigma"] / N,
                cm.Greens,
            ),
        ]
    except KeyError, TypeError, IndexError:
        vqs_specs = [
            (
                0,
                0,
                data_vqs["Energy"]["Mean"] / N,
                data_vqs["Energy"]["Sigma"] / N,
                cm.Blues,
            ),
            (
                0,
                1,
                data_vqs["mx_tot"]["Mean"] / N,
                data_vqs["mx_tot"]["Sigma"] / N,
                cm.Reds,
            ),
            (
                0,
                1,
                data_vqs["mz_tot"]["Mean"] / N,
                data_vqs["mz_tot"]["Sigma"] / N,
                cm.Greens,
            ),
        ]

    if has_free_energy:
        try:
            vqs_specs.append(
                (1, 0, data_vqs["FreeEnergy"]["value"] / N, None, cm.Greys)
            )
        except KeyError:
            vqs_specs.append(
                (
                    1,
                    0,
                    data_vqs["FreeEnergy"]["Mean"] / N,
                    data_vqs["FreeEnergy"]["Sigma"] / N,
                    cm.Greys,
                )
            )

    if has_entropy:
        vqs_specs.append(
            (
                1,
                1,
                data_vqs["Entropy"]["Mean"] / N,
                data_vqs["Entropy"]["Sigma"] / N,
                cm.Oranges,
            )
        )

    ref_specs = [
        (0, 0, data_ref["energy"] / N_exact, cm.Blues),
        (0, 1, data_ref["mx"] / N_exact, cm.Reds),
        (0, 1, data_ref["mz"] / N_exact, cm.Greens),
    ]
    if has_free_energy:
        ref_specs.append((1, 0, data_ref["freeEnergy"] / N_exact, cm.Greys))
    if has_entropy:
        ref_specs.append((1, 1, data_ref["entropy"] / N_exact, cm.Oranges))

    if data_ref:
        for row, col, y, y_color in ref_specs:
            ax = axs[row, col]
            ax.plot(
                data_ref["beta"],
                np.real(y),
                color=y_color(0.8),
                linestyle="-",
                label=f"ED($N$={N_exact})",
            )

    for row, col, y, yerr, y_color in vqs_specs:
        ax = axs[row, col]
        if y is not None and yerr is not None:
            ax.errorbar(
                data_vqs["beta"],
                np.real(y),
                yerr=yerr,
                color=y_color(0.5),
                marker="s",
                alpha=0.5,
                linestyle="None",
                label=vqs_name,
            )
        elif y is not None:
            ax.plot(
                data_vqs["beta"],
                np.real(y),
                color=y_color(0.5),
                marker="s",
                alpha=0.5,
                linestyle="None",
                label=vqs_name,
            )

        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
        ax.set_ylabel(y_labels[(row, col)])
        ax.set_xlabel(x_labels[row])
        ax.legend(loc="best")

    if Egs_exact is not None:
        axs[0, 0].axhline(
            y=Egs_exact / N,
            xmin=0,
            xmax=np.max(data_vqs["beta"]) + 1,
            linewidth=2,
            color="black",
            label=f"GS($N$={N})",
        )

    if has_free_energy:
        try:
            min_free_energy = np.min(np.real(data_vqs["FreeEnergy"]["value"]))
            max_free_energy = np.max(np.real(data_vqs["FreeEnergy"]["value"]))
        except KeyError:
            min_free_energy = np.min(np.real(data_vqs["FreeEnergy"]["Mean"]))
            max_free_energy = np.max(np.real(data_vqs["FreeEnergy"]["Mean"]))
        axs[1, 0].set_ylim([min_free_energy / N - 0.25, max_free_energy / N + 0.25])

    if has_entropy:
        axs[1, 1].axhline(
            y=np.log(2),
            xmin=np.min(data_vqs["beta"]) - 1,
            xmax=np.max(data_vqs["beta"]) + 1,
            linewidth=1.5,
            color="brown",
            label=r"$\ln(2)$",
        )
        axs[1, 1].set_ylim([0, np.log(2) + 0.1])

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}_vsBETA.pdf")
        fig.savefig(f"{dir_name}/{filename}_vsBETA.pdf")


def plot_data_vs_beta_for_ansatzes(
    data_vqs_list,
    label_vqs_list,
    data_ref,
    Egs_exact,
    title_str=None,
    filename=None,
    dir_name="Data_Beta",
):
    N_exact = data_ref["N"]

    fig, axs = plt.subplots(2, 2, figsize=FIG_SIZE_22)
    fig.suptitle(f"{title_str}")
    sub_titles = [
        r"$\langle H \rangle/N$",
        r"$\langle O \rangle/N$",
        r"$\beta F(\rho)/N$",
        r"$S(\rho)/N$",
    ]
    x_labels = [r"$\beta_R$", None, r"$\beta_R$", None]

    color_maps = [cm.Blues, cm.Reds, cm.Oranges, cm.Greens]

    for idx, ax in enumerate(axs.flatten()):
        num_curves = len(data_vqs_list)

        for i, data_vqs in enumerate(data_vqs_list):
            N = data_vqs["N"]
            plots = [
                (
                    data_vqs["Energy"]["Mean"]["real"] / N,
                    data_vqs["Energy"]["Sigma"] / N,
                ),
                (
                    data_vqs["mx_tot"]["Mean"]["real"] / N,
                    data_vqs["mx_tot"]["Sigma"] / N,
                ),
            ]

            if "FreeEnergy" in data_vqs:
                plots.append((data_vqs["FreeEnergy"]["value"] / N, None))

            if "Entropy" in data_vqs:
                plots.append(
                    (data_vqs["Entropy"]["Mean"] / N, data_vqs["Entropy"]["Sigma"] / N)
                )

            color = color_maps[idx](
                0.3 + 0.7 * (i / (num_curves - 1))
            )  # Gradual color change within [0.3, 1.0] range of the colormap
            ax.errorbar(
                data_vqs["beta"],
                plots[idx][0],
                yerr=plots[idx][1],
                color=color,
                marker=markers[i % len(markers)],
                alpha=0.5,
                linestyle="None",
                label=label_vqs_list[i],
            )

        exact_color = color_maps[idx](
            0.7
        )  # Use 0.7 as the color intensity for exact curves
        exact_plots = [
            (data_ref["energy"] / N_exact, Egs_exact / N),
            (data_ref["mx"] / N_exact, None),
            (data_ref["freeEnergy"] / N_exact, None),
            (data_ref["entropy"] / N_exact, None),
        ]

        ax.plot(
            data_ref["beta"],
            exact_plots[idx][0],
            color=exact_color,
            linestyle="-",
            label=f"ED($N$={N_exact})",
        )
        if exact_plots[idx][1] is not None:
            ax.axhline(
                y=exact_plots[idx][1],
                xmin=0,
                xmax=np.max(data_vqs["beta"]) + 1,
                linewidth=2,
                color="black",
                label=f"GS($N$={N})",
            )
        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
        ax.set_ylabel(sub_titles[idx])
        ax.set_xlabel(x_labels[idx])

        if idx == 2:
            min_free_energy = min(
                np.min(np.real(data_vqs["FreeEnergy"]["value"]))
                for data_vqs in data_vqs_list
            )
            max_free_energy = max(
                np.max(np.real(data_vqs["FreeEnergy"]["value"]))
                for data_vqs in data_vqs_list
            )
            ax.set_ylim([min_free_energy / N - 0.25, max_free_energy / N + 0.25])

        if idx == 3:
            ax.axhline(
                y=np.log(2),
                xmin=np.min(data_vqs["beta"]) - 1,
                xmax=np.max(data_vqs["beta"]) + 1,
                linewidth=1.5,
                color="brown",
                label=r"$\ln(2)$",
            )
            ax.set_ylim([0, np.log(2) + 0.1])

        ax.legend()

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}_vsBETA.pdf")
        fig.savefig(f"{dir_name}/{filename}_vsBETA.pdf")


def plot_data_vs_energy(
    data_vqs,
    data_ref,
    Egs_exact,
    title_str=None,
    filename=None,
    dir_name="DataLog_Beta",
):
    if data_vqs is None or len(data_vqs["beta"]) == 0:
        print("No data to plot")
        return

    N = int(data_vqs["N"])
    N_exact = int(data_ref["N"])
    vqs_name = data_vqs["name"]

    has_free_energy = "FreeEnergy" in data_vqs
    has_entropy = "Entropy" in data_vqs

    if has_free_energy or has_entropy:
        fig, axs = plt.subplots(2, 2, figsize=FIG_SIZE_22)
    else:
        fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=False)

    fig.suptitle(f"{title_str}")
    y_labels = {
        (0, 0): r"$\langle H \rangle/N$",
        (0, 1): r"$\langle O \rangle/N$",
        (1, 0): r"$\beta F(\rho)/N$",
        (1, 1): r"$S(\rho)/N$",
    }
    x_labels = ["$E / N$"] * 4

    try:
        vqs_specs = [
            (
                0,
                0,
                data_vqs["Energy"]["Mean"]["real"] / N,
                data_vqs["Energy"]["Sigma"] / N,
                cm.Blues,
            ),
            (
                0,
                1,
                data_vqs["mx_tot"]["Mean"]["real"] / N,
                data_vqs["mx_tot"]["Sigma"] / N,
                cm.Reds,
            ),
            (
                0,
                1,
                data_vqs["mz_tot"]["Mean"]["real"] / N,
                data_vqs["mz_tot"]["Sigma"] / N,
                cm.Greens,
            ),
        ]
    except KeyError, TypeError, IndexError:
        vqs_specs = [
            (
                0,
                0,
                data_vqs["Energy"]["Mean"] / N,
                data_vqs["Energy"]["Sigma"] / N,
                cm.Blues,
            ),
            (
                0,
                1,
                data_vqs["mx_tot"]["Mean"] / N,
                data_vqs["mx_tot"]["Sigma"] / N,
                cm.Reds,
            ),
            (
                0,
                1,
                data_vqs["mz_tot"]["Mean"] / N,
                data_vqs["mz_tot"]["Sigma"] / N,
                cm.Greens,
            ),
        ]

    if has_free_energy:
        try:
            vqs_specs.append(
                (1, 0, data_vqs["FreeEnergy"]["value"] / N, None, cm.Greys)
            )
        except KeyError:
            vqs_specs.append(
                (
                    1,
                    0,
                    data_vqs["FreeEnergy"]["Mean"] / N,
                    data_vqs["FreeEnergy"]["Sigma"] / N,
                    cm.Greys,
                )
            )

    if has_entropy:
        vqs_specs.append(
            (
                1,
                1,
                data_vqs["Entropy"]["Mean"] / N,
                data_vqs["Entropy"]["Sigma"] / N,
                cm.Oranges,
            )
        )

    ref_specs = [
        (0, 0, data_ref["energy"] / N_exact, cm.Blues),
        (0, 1, data_ref["mx"] / N_exact, cm.Reds),
        (0, 1, data_ref["mz"] / N_exact, cm.Greens),
    ]
    if has_free_energy:
        ref_specs.append((1, 0, data_ref["freeEnergy"] / N_exact, cm.Greys))
    if has_entropy:
        ref_specs.append((1, 1, data_ref["entropy"] / N_exact, cm.Oranges))

    if data_ref:
        for row, col, y, y_color in ref_specs:
            ax = axs[row, col]
            ax.plot(
                data_ref["energy"] / N_exact,
                y,
                color=y_color(0.8),
                linestyle="-",
                label=f"ED($N$={N_exact})",
            )

    if isinstance(data_vqs["Energy"]["Mean"], dict):
        data_vqs_energy = data_vqs["Energy"]["Mean"]["real"] / N
    else:
        data_vqs_energy = data_vqs["Energy"]["Mean"] / N

    for row, col, y, yerr, y_color in vqs_specs:
        ax = axs[row, col]
        if y is not None:
            ax.errorbar(
                data_vqs_energy,
                y,
                yerr=yerr,
                color=y_color(0.5),
                marker="s",
                alpha=0.5,
                linestyle="None",
                label=vqs_name,
            )

        min_energy = (
            np.min(
                data_vqs_energy[~np.isnan(data_vqs_energy) & ~np.isinf(data_vqs_energy)]
            )
            if np.any(np.isnan(data_vqs_energy) | np.isinf(data_vqs_energy))
            else np.min(data_vqs_energy)
        )
        ax.set_xlim([min_energy - 0.1, 0])
        ax.set_ylabel(y_labels[(row, col)])
        ax.set_xlabel(x_labels[row])
        ax.legend(loc="best")

    if Egs_exact is not None:
        axs[0, 0].axhline(
            y=Egs_exact / N,
            xmin=np.min(data_vqs_energy) - 1,
            xmax=0,
            linewidth=2,
            color="black",
            label=f"GS($N$={N})",
        )

    if has_free_energy:
        try:
            min_free_energy = np.min(np.real(data_vqs["FreeEnergy"]["value"]))
            max_free_energy = np.max(np.real(data_vqs["FreeEnergy"]["value"]))
        except KeyError:
            min_free_energy = np.min(np.real(data_vqs["FreeEnergy"]["Mean"]))
            max_free_energy = np.max(np.real(data_vqs["FreeEnergy"]["Mean"]))
        axs[1, 0].set_ylim([min_free_energy / N - 0.25, max_free_energy / N + 0.25])

    if has_entropy:
        axs[1, 1].axhline(
            y=np.log(2),
            xmin=np.min(data_vqs_energy) - 1,
            xmax=np.max(data_vqs_energy) + 2,
            linewidth=1.5,
            color="brown",
            label=r"$\ln(2)$",
        )
        axs[1, 1].set_ylim([0, np.log(2) + 0.1])

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}_vsENERGY.pdf")
        fig.savefig(f"{dir_name}/{filename}_vsENERGY.pdf")


def plot_data_entropy_vs_energy(
    data_ref,
    data_vqs,
    label_ref=None,
    label_vqs=None,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="Data_Beta",
):
    if data_vqs is None:
        print("No data to plot")
        return

    has_entropy = "Entropy" in data_vqs

    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, ax = plt.subplots(figsize=FIG_SIZE_11)

    if title_str:
        fig.suptitle(f"{title_str}")

    y_label = r"$\langle S \rangle/N$"
    x_label = "$E / N$"

    vqs_spec = (
        data_vqs["Entropy"]["Mean"] / N,
        data_vqs["Entropy"]["Sigma"] / N,
        cm.Oranges,
        "Energy",
    )
    ref_spec = (data_ref["entropy"] / N_exact, cm.Oranges, "Entropy")

    if data_ref:
        y, y_color, obs_name = ref_spec
        ax.plot(
            data_ref["energy"] / N_exact,
            data_ref["entropy"] / N_exact,
            color=y_color(0.8),
            linestyle="-",
            label=f"{label_ref}, {obs_name}",
        )

    y, yerr, y_color, obs_name = vqs_spec
    if y is not None:
        ax.errorbar(
            data_vqs["Energy"]["Mean"] / N,
            y,
            yerr=yerr,
            color=y_color(0.5),
            marker="s",
            alpha=0.5,
            linestyle="None",
            label=f"{label_vqs}, {obs_name}",
        )

    if has_entropy:
        ax.axhline(
            y=np.log(2),
            xmin=np.min(np.real(data_vqs["Energy"]["Mean"]) / N) - 1,
            xmax=np.max(np.real(data_vqs["Energy"]["Mean"]) / N) + 2,
            linewidth=1.5,
            color="brown",
            label=r"$\ln(2)$",
        )
        ax.set_ylim([0, np.log(2) + 0.1])

    ax.set_xlim([np.min(data_vqs["Energy"]["Mean"]) / N - 0.02, 0])

    ax.set_ylabel(y_label)
    ax.set_xlabel(x_label)

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_data_free_energy_and_entropy_vs_beta(
    data_ref,
    data_vqs,
    label_ref=None,
    label_vqs=None,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="Data_Beta",
):
    if data_vqs is None:
        print("No data to plot")
        return

    has_free_energy = "FreeEnergy" in data_vqs
    has_entropy = "Entropy" in data_vqs

    if not has_free_energy and not has_entropy:
        print("No data to plot")
        return

    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=False)

    if title_str:
        fig.suptitle(f"{title_str}")
    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    if data_ref:
        ref_specs = [
            (0, 0, data_ref["freeEnergy"] / N_exact, cm.Greys),
            (0, 1, data_ref["entropy"] / N_exact, cm.Oranges),
        ]
        for row, col, y, y_color in ref_specs:
            ax = axs[row, col]
            ax.plot(
                data_ref["beta"],
                y,
                color=y_color(0.8),
                linestyle="-",
                label=f"ED($N$={N_exact})",
            )

    vqs_specs = [
        (
            0,
            0,
            data_vqs["FreeEnergy"]["Mean"] / N,
            data_vqs["FreeEnergy"]["Sigma"] / N,
            cm.Greys,
            "Free Energy",
        ),
        (
            0,
            1,
            data_vqs["Entropy"]["Mean"] / N,
            data_vqs["Entropy"]["Sigma"] / N,
            cm.Oranges,
            "Entropy",
        ),
    ]

    for row, col, y, yerr, y_color, obs_name in vqs_specs:
        ax = axs[row, col]
        ax.errorbar(
            data_vqs["beta"],
            y,
            yerr=yerr,
            color=y_color(0.5),
            marker="s",
            alpha=0.5,
            linestyle="None",
            label=f"{label_vqs}, {obs_name}",
        )

        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
        ax.set_ylabel(obs_name + r"$/N$")
        ax.set_xlabel(x_label)
        ax.legend(loc="best")

    if has_free_energy:
        try:
            min_free_energy = np.min(np.real(data_vqs["FreeEnergy"]["value"]))
            max_free_energy = np.max(np.real(data_vqs["FreeEnergy"]["value"]))
        except KeyError:
            min_free_energy = np.min(np.real(data_vqs["FreeEnergy"]["Mean"]))
            max_free_energy = np.max(np.real(data_vqs["FreeEnergy"]["Mean"]))
        axs[0, 0].set_ylim([min_free_energy / N - 0.25, max_free_energy / N + 0.25])

    if has_entropy:
        axs[0, 1].axhline(
            y=np.log(2),
            xmin=np.min(data_vqs["beta"]) - 1,
            xmax=np.max(data_vqs["beta"]) + 1,
            linewidth=1.5,
            color="brown",
            label=r"$\ln(2)$",
        )
        axs[0, 1].set_ylim([0, np.log(2) + 0.1])

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")
