import numpy as np
import json, time

import matplotlib.pyplot as plt

plt.rcParams["savefig.dpi"] = 300
plt.rcParams["figure.dpi"] = 300
plt.rcParams["font.size"] = 12
plt.rcParams["legend.fontsize"] = 10
plt.rcParams["font.family"] = "serif"
plt.rcParams["lines.markersize"] = 4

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


def plot_optimization_pure(
    data,
    N,
    ma_name_short=None,
    Egs_exact=None,
    Ngs_exact=None,
    title_str="",
    filename_saveto=None,
):
    fig, axs = plt.subplots(3, 2, figsize=(10, 8))
    fig.suptitle(title_str)
    alpha = 0.7

    ax = axs[0, 0]
    ax.plot(
        data["Energy"]["iters"],
        np.array(data["Energy"]["Mean"]["real"]) / N,
        color="blue",
        alpha=alpha,
        linestyle="-",
        label=ma_name_short,
    )
    ax.set_ylabel(r"$\langle H \rangle/N$")
    if Egs_exact:
        ax.axhline(
            y=Egs_exact / Ngs_exact,
            xmin=0,
            xmax=data["Energy"]["iters"][-1],
            linewidth=2,
            color="black",
            label=f"GS($N$={Ngs_exact})",
        )
    ax.legend()

    ax = axs[0, 1]
    ax.plot(
        data["corrxx"]["iters"],
        data["corrxx"]["Mean"]["real"] / N,
        color="orange",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_x^i \sigma_x^j\\rangle/N$",
    )
    ax.plot(
        data["corryy"]["iters"],
        data["corryy"]["Mean"]["real"] / N,
        color="green",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_y^i \sigma_y^j\\rangle/N$",
    )
    ax.plot(
        data["corrzz"]["iters"],
        data["corrzz"]["Mean"]["real"] / N,
        color="purple",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_z^i \sigma_z^j\\rangle/N$",
    )
    ax.set_ylabel(r"Observables")
    ax.legend()

    ax = axs[1, 1]
    ax.plot(
        data["mx_tot"]["iters"],
        data["mx_tot"]["Mean"]["real"] / N,
        color="orange",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_x^i \\rangle/N$",
    )
    ax.plot(
        data["my_tot"]["iters"],
        data["my_tot"]["Mean"]["real"] / N,
        color="green",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_y^i \\rangle/N$",
    )
    ax.plot(
        data["mz_tot"]["iters"],
        np.array(data["mz_tot"]["Mean"]["real"]) / N,
        color="purple",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_z^i \\rangle/N$",
    )
    ax.set_ylabel(r"Observables")
    ax.legend()

    ax = axs[1, 0]
    ax.plot(
        data["mx_tot_sign"]["iters"],
        data["mx_tot_sign"]["Mean"]["real"] / N,
        color="orange",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_x^i(-1)^i \\rangle/N$",
    )
    ax.plot(
        data["my_tot_sign"]["iters"],
        data["my_tot_sign"]["Mean"]["real"] / N,
        color="green",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_y^i(-1)^i \\rangle/N$",
    )
    ax.plot(
        data["mz_tot_sign"]["iters"],
        data["mz_tot_sign"]["Mean"]["real"] / N,
        color="purple",
        alpha=alpha,
        linestyle="-",
        label="$\\langle \sigma_z^i(-1)^i \\rangle/N$",
    )
    ax.set_ylabel(r"Observables")
    ax.legend()

    ax = axs[2, 0]
    ax.plot(
        data["Energy"]["iters"],
        data["Energy"]["R_hat"],
        color="grey",
        marker="s",
        markersize=1,
        alpha=alpha,
        linestyle="None",
    )
    ax.set_ylabel(r"$R_{hat}$")
    ax.set_xlabel("Iterations")

    ax = axs[2, 1]
    ax.plot(
        data["acceptance"]["iters"],
        data["acceptance"]["value"],
        color="red",
        alpha=alpha,
        linestyle="-",
        label="$\|\\psi_s\|^2$",
    )
    ax.set_ylabel(r"Acceptance ratios")
    ax.set_xlabel("Iterations")
    ax.legend()

    plt.tight_layout()

    if filename_saveto:
        plt.savefig(f"Figs/{filename_saveto}.pdf")


def plot_optimization_mixed(data, N, title_str="", filename_saveto=None):

    fig, axs = plt.subplots(3, 2, figsize=(9, 8))
    fig.suptitle(title_str)
    alpha = 0.7

    ax = axs[0, 0]
    ax.plot(
        data["FreeEnergy(Beta)"]["iters"],
        data["FreeEnergy(Beta)"]["value"] / N,
        color="black",
        alpha=alpha,
        linestyle="-",
    )
    ax.set_ylabel(r"$\beta F(\rho)/N$")

    ax = axs[1, 0]
    ax.plot(
        data["Entropy"]["iters"],
        data["Entropy"]["Mean"] / N,
        color="orange",
        alpha=alpha,
        linestyle="-",
    )
    ax.set_ylabel(r"$S(\rho)/N$")
    ax.set_xlabel("Iterations")

    ax = axs[2, 0]
    ax.plot(
        data["Energy"]["iters"],
        data["Energy"]["Mean"]["real"] / N,
        color="blue",
        alpha=alpha,
        linestyle="-",
    )
    ax.set_ylabel(r"$\langle H \rangle/N$")
    ax.set_xlabel("Iterations")

    ax = axs[0, 1]
    ax.plot(
        data["mx_tot"]["iters"],
        data["mx_tot"]["Mean"]["real"] / N,
        color="red",
        alpha=alpha,
        linestyle="-",
        label="$m_x/N$",
    )
    ax.plot(
        data["mz_tot"]["iters"],
        data["mz_tot"]["Mean"]["real"] / N,
        color="green",
        alpha=alpha,
        linestyle="-",
        label="$m_z/N$",
    )
    ax.set_ylabel(r"Observables")
    ax.legend()

    ax = axs[1, 1]
    ax.plot(
        data["Energy"]["iters"],
        data["Energy"]["R_hat"],
        color="grey",
        marker="s",
        markersize=1,
        alpha=alpha,
        linestyle="None",
    )
    ax.set_ylabel(r"$R_{hat}$")
    ax.set_xlabel("Iterations")

    try:
        ax = axs[2, 1]
        ax.plot(
            data["acceptance"]["iters"],
            data["acceptance"]["value"],
            color="purple",
            alpha=alpha,
            linestyle="-",
            label="$\\rho_{ss'}$",
        )
        ax.plot(
            data["acceptance_diag"]["iters"],
            data["acceptance_diag"]["value"],
            color="brown",
            alpha=alpha,
            linestyle="-",
            label="$\\rho_s$",
        )
        ax.set_ylabel(r"Acceptance ratios")
        ax.set_xlabel("Iterations")
        ax.legend()
    except:
        pass

    plt.tight_layout()

    if filename_saveto:
        plt.savefig(f"Figs/{filename_saveto}.pdf")


def plot_beta(data_vqs, data_exact, Egs_exact, title_str=None, filename_saveto=None):
    N = data_vqs["N"]
    N_exact = data_exact["N"]
    vqs_name = data_vqs["name"]

    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    fig.suptitle(f"{title_str}")

    ax = axs[0, 0]
    ax.errorbar(
        data_vqs["beta"],
        data_vqs["Energy"]["Mean"]["real"] / N,
        yerr=data_vqs["Energy"]["Sigma"] / N,
        color="blue",
        marker="s",
        alpha=0.5,
        linestyle="None",
        label=vqs_name,
    )
    if data_exact:
        ax.plot(
            data_exact["beta"],
            data_exact["energy"] / N_exact,
            color="blue",
            alpha=0.5,
            linestyle="-",
            label=f"ED($N$={N_exact})",
        )
    ax.set_xlim([0, np.max(data_vqs["beta"])])
    ax.set_ylabel(r"$\langle H \rangle/N$")  # ax.set_xlabel(r'$\beta$')
    if Egs_exact:
        ax.axhline(
            y=Egs_exact / N,
            xmin=0,
            xmax=data_vqs["beta"][-1],
            linewidth=2,
            color="black",
            label=f"GS($N$={N})",
        )
    ax.legend()

    ax = axs[1, 0]
    ax.plot(
        data_vqs["beta"],
        data_vqs["FreeEnergy(Beta)"]["value"] / N,
        color="grey",
        marker="s",
        alpha=0.5,
        linestyle="None",
        label=vqs_name,
    )

    if data_exact:
        ax.plot(
            data_exact["beta"],
            data_exact["freeEnergy"] / N_exact,
            color="grey",
            alpha=0.5,
            linestyle="-",
            label=f"ED($N$={N_exact})",
        )
    ax.set_xlim([0, np.max(data_vqs["beta"])])
    ax.set_ylim(
        [
            np.min(data_vqs["FreeEnergy(Beta)"]["value"]) / N - 0.25,
            np.max(data_vqs["FreeEnergy(Beta)"]["value"]) / N + 0.25,
        ]
    )
    ax.set_ylabel(r"$\beta F(\rho)/N$")
    ax.set_xlabel(r"$\beta_R$")
    ax.legend()

    ax = axs[0, 1]
    ax.errorbar(
        data_vqs["beta"],
        data_vqs["mx_tot"]["Mean"]["real"] / N,
        yerr=data_vqs["mx_tot"]["Sigma"] / N,
        color="red",
        marker="^",
        alpha=0.5,
        linestyle="None",
        label=f"$m_x$({vqs_name})",
    )
    ax.errorbar(
        data_vqs["beta"],
        data_vqs["mz_tot"]["Mean"]["real"] / N,
        yerr=data_vqs["mz_tot"]["Sigma"] / N,
        color="green",
        marker="o",
        alpha=0.5,
        linestyle="None",
        label=f"$m_z$({vqs_name})",
    )
    if data_exact:
        ax.plot(
            data_exact["beta"],
            data_exact["mx"] / N_exact,
            color="red",
            alpha=0.5,
            linestyle="-",
            label=f"$m_x$(ED, $N$={N_exact})",
        )
        ax.plot(
            data_exact["beta"],
            data_exact["mz"] / N_exact,
            color="green",
            alpha=0.5,
            linestyle="-",
            label=f"$m_z$(ED, $N$={N_exact})",
        )

    ax.set_xlim([0, np.max(data_vqs["beta"])])
    ax.set_ylabel(r"$\langle O \rangle/N$")  # ax.set_xlabel(r'$\beta$')
    ax.legend()

    ax = axs[1, 1]
    ax.errorbar(
        data_vqs["beta"],
        data_vqs["Entropy"]["Mean"] / N,
        yerr=data_vqs["Entropy"]["Sigma"] / N,
        color="orange",
        marker="s",
        alpha=0.5,
        linestyle="None",
        label=vqs_name,
    )
    ax.axhline(
        y=np.log(2),
        xmin=np.min(data_vqs["beta"]) - 1,
        xmax=np.max(data_vqs["beta"]) + 1,
        linewidth=1.5,
        color="brown",
        label=f"$\ln(2)$",
    )
    if data_exact:
        ax.plot(
            data_exact["beta"],
            data_exact["entropy"] / N_exact,
            color="orange",
            alpha=0.5,
            linestyle="-",
            label=f"ED($N$={N_exact})",
        )  # , marker='o'
    ax.legend()
    ax.set_xlim([0, np.max(data_vqs["beta"])])
    ax.set_ylim([0, np.log(2) + 0.1])
    ax.set_ylabel(r"$S(\rho)/N$")
    ax.set_xlabel(r"$\beta_R$")

    if filename_saveto:
        plt.savefig(f"ResultFigs/{filename_saveto}.pdf")


def plot_data_energy(
    *data_args,
    title=None,
    Egs=None,
    filename_saveto=None,
    ylim=None,
    ref_E=None,
    ref_label=None,
):
    """
    Plot the energy of data.
    """

    fig, ax = plt.subplots()
    if title:
        ax.set_title(title)
    for data, data_name in data_args:
        data = dict_tree_lists_to_dict_tree_arrays(data)
        energy = data["Energy"]
        ax.errorbar(
            energy["iters"],
            energy["Mean"]["real"],
            yerr=energy["Sigma"],
            label=data_name,
        )

    if Egs is not None:
        ax.axhline(
            y=Egs,
            xmin=0,
            xmax=energy["iters"][-1],
            linewidth=2,
            color="k",
            label="Exact GS",
        )

    if ref_E is not None and ref_label:
        ax.axhline(
            y=ref_E,
            xmin=0,
            xmax=energy["iters"][-1],
            linewidth=2,
            color="grey",
            linestyle="-",
            label=ref_label,
        )

    if ylim:
        ax.set_ylim(ylim)

    ax.set_xlabel("Iterations")
    ax.set_ylabel("Energy")
    ax.legend(frameon=False)

    if filename_saveto:
        fig.savefig(f"ResultFigs/{filename_saveto}.pdf")


def plot_data_energy_density(
    *data_args,
    N,
    title=None,
    Egs=None,
    filename_saveto=None,
    ylim=None,
    ref_Edensity=None,
    ref_label=None,
):
    """
    Plot the energy density of data.
    """

    fig, ax = plt.subplots(figsize=(8, 6))
    if title:
        ax.set_title(title)
    for data, data_name in data_args:
        data = dict_tree_lists_to_dict_tree_arrays(data)
        energy = data["Energy"]
        ax.errorbar(
            energy["iters"],
            energy["Mean"]["real"] / N,
            yerr=energy["Sigma"] / N,
            label=data_name,
        )

    if Egs is not None:
        ax.axhline(
            y=Egs / N,
            xmin=0,
            xmax=energy["iters"][-1],
            linewidth=2,
            color="k",
            label="Exact GS",
        )

    if ref_Edensity is not None and ref_label:
        ax.axhline(
            y=ref_Edensity,
            xmin=0,
            xmax=energy["iters"][-1],
            linewidth=2,
            color="grey",
            linestyle="-",
            label=ref_label,
        )

    if ylim:
        ax.set_ylim(ylim)

    ax.set_xlabel("Iterations")
    ax.set_ylabel("Energy Density")
    # ax.legend(frameon=False)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

    plt.tight_layout()

    if filename_saveto:
        fig.savefig(f"ResultFigs/{filename_saveto}.pdf")
