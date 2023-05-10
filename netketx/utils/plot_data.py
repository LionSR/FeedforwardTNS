import numpy as np

from .load_state import ensure_dir

import matplotlib.pyplot as plt
import matplotlib.cm as cm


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

from copy import deepcopy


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

    data_specs = [
        (1, 0, data["Energy"]["iters"], data["Energy"]["Mean"]["real"] / N),
        (1, 1, data["mx_tot"]["iters"], data["mx_tot"]["Mean"]["real"] / N),
        (1, 1, data["mz_tot"]["iters"], data["mz_tot"]["Mean"]["real"] / N),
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


def plot_beta(data_vqs, data_ref, Egs_exact, title_str=None, filename_saveto=None):
    N = int(data_vqs["N"])
    N_exact = int(data_ref["N"])
    vqs_name = data_vqs["name"]

    has_free_energy = "FreeEnergy" in data_vqs
    has_entropy = "Entropy" in data_vqs

    if has_free_energy or has_entropy:
        fig, axs = plt.subplots(2, 2, figsize=(10, 7.5))
    else:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.25), squeeze=False)

    fig.suptitle(f"{title_str}")
    sub_titles = {(0, 0): r"$\langle H \rangle/N$", (0, 1): r"$\langle O \rangle/N$", (1, 0): r"$\beta F(\rho)/N$", (1, 1): r"$S(\rho)/N$"}
    x_labels = [r"$\beta_R$"] * 4

    data_specs = [
        (0, 0, data_vqs["Energy"]["Mean"]["real"] / N, data_vqs["Energy"]["Sigma"] / N, cm.Blues),
        (0, 1, data_vqs["mx_tot"]["Mean"]["real"] / N, data_vqs["mx_tot"]["Sigma"] / N, cm.Reds),
        (0, 1, data_vqs["mz_tot"]["Mean"]["real"] / N, data_vqs["mz_tot"]["Sigma"] / N, cm.Greens),
    ]

    if has_free_energy:
        data_specs.append((1, 0, data_vqs["FreeEnergy"]["value"] / N, None, cm.Greys))

    if has_entropy:
        data_specs.append((1, 1, data_vqs["Entropy"]["Mean"] / N, data_vqs["Entropy"]["Sigma"] / N, cm.Oranges))

    exact_specs = [
        (0, 0, data_ref["energy"] / N_exact, cm.Blues),
        (0, 1, data_ref["mx"] / N_exact, cm.Reds),
        (0, 1, data_ref["mz"] / N_exact, cm.Greens),
    ]
    if has_free_energy:
        exact_specs.append((1, 0, data_ref["freeEnergy"] / N_exact, cm.Greys))
    if has_entropy:
        exact_specs.append((1, 1, data_ref["entropy"] / N_exact, cm.Oranges))

    if data_ref:
        for row, col, y, y_color in exact_specs:
            ax = axs[row, col]
            ax.plot(data_ref["beta"], y, color=y_color(0.8), linestyle="-", label=f"ED($N$={N_exact})")

    for row, col, y, yerr, y_color in data_specs:
        ax = axs[row, col]
        if y is not None:
            ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=vqs_name)

        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
        ax.set_ylabel(sub_titles[(row, col)])
        ax.set_xlabel(x_labels[row])
        ax.legend(loc="best")

    if Egs_exact is not None:
        axs[0, 0].axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")

    if has_free_energy:
        min_free_energy = np.min(data_vqs["FreeEnergy"]["value"])
        max_free_energy = np.max(data_vqs["FreeEnergy"]["value"])
        axs[1, 0].set_ylim([min_free_energy / N - 0.25, max_free_energy / N + 0.25])

    if has_entropy:
        axs[1, 1].axhline(
            y=np.log(2), xmin=np.min(data_vqs["beta"]) - 1, xmax=np.max(data_vqs["beta"]) + 1, linewidth=1.5, color="brown", label=f"$\ln(2)$"
        )
        axs[1, 1].set_ylim([0, np.log(2) + 0.1])

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"ResultFigs/{filename_saveto}.pdf")
        fig.savefig(f"ResultFigs/{filename_saveto}.pdf")


def plot_beta_all(data_vqs_args, label_vqs_list, data_ref, Egs_exact, title_str=None, filename_saveto=None):
    N_exact = data_ref["N"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5))
    fig.suptitle(f"{title_str}")
    sub_titles = [r"$\langle H \rangle/N$", r"$\langle O \rangle/N$", r"$\beta F(\rho)/N$", r"$S(\rho)/N$"]
    x_labels = [r"$\beta_R$", None, r"$\beta_R$", None]

    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    color_maps = [cm.Blues, cm.Reds, cm.Oranges, cm.Greens]

    for idx, ax in enumerate(axs.flatten()):
        num_curves = len(data_vqs_args)

        for i, data_vqs in enumerate(data_vqs_args):
            N = data_vqs["N"]
            plots = [
                (data_vqs["Energy"]["Mean"]["real"] / N, data_vqs["Energy"]["Sigma"] / N),
                (data_vqs["mx_tot"]["Mean"]["real"] / N, data_vqs["mx_tot"]["Sigma"] / N),
            ]

            if "FreeEnergy" in data_vqs:
                plots.append((data_vqs["FreeEnergy"]["value"] / N, None))

            if "Entropy" in data_vqs:
                plots.append((data_vqs["Entropy"]["Mean"] / N, data_vqs["Entropy"]["Sigma"] / N))

            color = color_maps[idx](0.3 + 0.7 * (i / (num_curves - 1)))  # Gradual color change within [0.3, 1.0] range of the colormap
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

        exact_color = color_maps[idx](0.7)  # Use 0.7 as the color intensity for exact curves
        exact_plots = [
            (data_ref["energy"] / N_exact, Egs_exact / N),
            (data_ref["mx"] / N_exact, None),
            (data_ref["freeEnergy"] / N_exact, None),
            (data_ref["entropy"] / N_exact, None),
        ]

        ax.plot(data_ref["beta"], exact_plots[idx][0], color=exact_color, linestyle="-", label=f"ED($N$={N_exact})")
        if exact_plots[idx][1] is not None:
            ax.axhline(y=exact_plots[idx][1], xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")
        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
        ax.set_ylabel(sub_titles[idx])
        ax.set_xlabel(x_labels[idx])

        if idx == 2:
            min_free_energy = min(np.min(data_vqs["FreeEnergy"]["value"]) for data_vqs in data_vqs_args)
            max_free_energy = max(np.max(data_vqs["FreeEnergy"]["value"]) for data_vqs in data_vqs_args)
            ax.set_ylim([min_free_energy / N - 0.25, max_free_energy / N + 0.25])

        if idx == 3:
            ax.axhline(
                y=np.log(2), xmin=np.min(data_vqs["beta"]) - 1, xmax=np.max(data_vqs["beta"]) + 1, linewidth=1.5, color="brown", label=f"$\ln(2)$"
            )
            ax.set_ylim([0, np.log(2) + 0.1])

        ax.legend()

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"ResultFigs/{filename_saveto}.pdf")
        fig.savefig(f"ResultFigs/{filename_saveto}.pdf")


def plot_data_energy(data_list, label_list, N=None, title=None, Egs_exact=None, filename_saveto=None, ylim=None, E_ref=None, label_ref=None):
    """
    Plot the energy or energy density of data.
    """

    # Ensure both data_list and label_list are lists or tuples
    data_list = data_list if isinstance(data_list, (list, tuple)) else [data_list]
    label_list = label_list if isinstance(label_list, (list, tuple)) else [label_list]

    fig, ax = plt.subplots()
    if title:
        ax.set_title(title)

    for data, data_name in zip(data_list, label_list):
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
    if filename_saveto:
        ensure_dir(f"ResultFigs/{filename_saveto}.pdf")
        fig.savefig(f"ResultFigs/{filename_saveto}.pdf")


def plot_data_energy_error(data_list, label_list, N=None, title=None, Egs_exact=None, filename_saveto=None, ylim=None):
    """
    Plot the energy or energy density of data.
    """

    # Ensure both data_list and label_list are lists or tuples
    data_list = data_list if isinstance(data_list, (list, tuple)) else [data_list]
    label_list = label_list if isinstance(label_list, (list, tuple)) else [label_list]

    fig, ax = plt.subplots()
    if title:
        ax.set_title(title)

    for data, data_name in zip(data_list, label_list):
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
    if filename_saveto:
        ensure_dir(f"ResultFigs/{filename_saveto}.pdf")
        fig.savefig(f"ResultFigs/{filename_saveto}.pdf")
