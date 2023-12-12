import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from .file_ops import ensure_dir
from .plot_hdf5 import get_value_or_none

from scipy.interpolate import interp1d


dpi = 300
plt.rcParams.update(
    {
        "savefig.dpi": dpi,
        "figure.dpi": dpi,
        "font.size": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
        "legend.title_fontsize": 7,
        "text.usetex": True,
        "font.family": "serif",
        "lines.markersize": 2,
    }
)
markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

# convert points to inches
width_inches_single = 246.0 / 72.27
width_inches_double = 510 / 72.27

# convert inches to pixels
width_pixels_single = width_inches_single * dpi
width_pixels_double = width_inches_double * dpi

# Calculate the heights based on the aspect ratios of your original sizes
# height_11_pixels = width_pixels_single * (4.25 / 5)
# height_11_pixels = width_pixels_single * (2 / 3)
height_11_pixels = width_pixels_single * (3 / 5)
height_12_pixels = width_pixels_single * (4.25 / 10)
# height_12_pixels = width_pixels_single * (4.25 / 10)
height_13_pixels = width_pixels_double * (4.25 / 15)
height_22_pixels = width_pixels_single * (7.5 / 10)

# Convert pixel sizes back to inches for matplotlib
FIG_SIZE_11 = (width_pixels_single / dpi, height_11_pixels / dpi)
FIG_SIZE_12 = (width_pixels_single / dpi, height_12_pixels / dpi)
FIG_SIZE_13 = (width_pixels_double / dpi, height_13_pixels / dpi)
FIG_SIZE_22 = (width_pixels_single / dpi, height_22_pixels / dpi)


def plotPaper_freeEnergy_vs_beta_for_ansatzes(
    data_ref, data_vqs_list, label_ref, label_vqs_list, plot_relative_error=False, title_str=None, filename=None, dir_name="DataEval_Beta"
):
    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No freeEnergy to plot")
        return None

    has_free_energy = "FreeEnergy" in data_vqs_list[0]

    if not has_free_energy:
        print("No freeEnergy to plot")
        return None

    num_curves = len(data_vqs_list)
    N_exact = int(data_ref["N"])

    fig, ax = plt.subplots(figsize=FIG_SIZE_11)
    if title_str:
        fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    y_label = r"$\beta F(\rho)/N$" if not plot_relative_error else r"$\delta F(\rho)/ F(\rho)$"

    if data_ref and "freeEnergy" in data_ref and plot_relative_error is False:
        ax.plot(data_ref["beta"], data_ref["freeEnergy"] / N_exact, color=cm.Greys(0.8), linestyle="-", label=f"ED($N$={N_exact})")

        free_energy_min = np.min(np.real(data_vqs_list[0]["FreeEnergy"]))
        free_energy_max = np.max(np.real(data_vqs_list[0]["FreeEnergy"]))
        ax.set_ylim([free_energy_min / N_exact - 0.25, free_energy_max / N_exact + 0.25])

    beta_min = np.min(data_vqs_list[0]["beta"])
    beta_max = np.max(data_vqs_list[0]["beta"])

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        if plot_relative_error:
            # Interpolate data_ref to match beta values in data_vqs
            interp_func_freeEnergy = interp1d(data_ref["beta"], data_ref["freeEnergy"], kind="cubic", fill_value="extrapolate")
            interpolated_ref_freeEnergy = interp_func_freeEnergy(data_vqs["beta"])
            # Calculate relative error
            relative_error_freeEnergy = np.abs((data_vqs["FreeEnergy"] - interpolated_ref_freeEnergy) / interpolated_ref_freeEnergy)
            y = relative_error_freeEnergy
            yerr = None
        else:
            y = data_vqs["FreeEnergy"] / N
            yerr = data_vqs.get("FreeEnergy_err", None) / N if data_vqs.get("FreeEnergy_err", None) is not None else None

        color = cm.Greys(0.3 + 0.7 * (i / (num_curves - 1))) if num_curves > 1 else cm.Greys(0.5)

        if y is not None:
            ax.errorbar(data_vqs["beta"], np.real(y), yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}")

        if plot_relative_error:
            # use log scale for y axis
            ax.set_yscale("log")
            ax.set_yticks([1e-3, 1e-2, 1e-1])

        ax.set_xlim([0, beta_max + 0.02])
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight")


def plotPaper_freeEnergy_energy_entropy_vs_beta_for_ansatzes(
    data_ref, data_vqs_list, label_ref, label_vqs_list, plot_relative_error=False, title_str=None, filename=None, dir_name="DataEval_Beta/Models"
):
    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No freeEnergy/entropy to plot")
        return None

    has_free_energy = "FreeEnergy" in data_vqs_list[0]
    has_entropy = "Entropy" in data_vqs_list[0]

    if not has_free_energy and not has_entropy:
        print("No freeEnergy/entropy to plot")
        return None

    num_curves = len(data_vqs_list)
    N_exact = int(data_ref["N"])

    fig, axs = plt.subplots(1, 3, figsize=FIG_SIZE_13, squeeze=False)
    if title_str:
        fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    if plot_relative_error:
        y_labels = {
            (0, 0): r"$\delta F(\rho)/ F(\rho)$",
            (0, 1): r"$\delta \langle H \rangle/ \langle H \rangle$",
            (0, 2): r"$\delta S(\rho)/ S(\rho)$",
        }
    else:
        y_labels = {
            (0, 0): r"$\beta F(\rho)/N$",
            (0, 1): r"$\langle H \rangle/N$",
            (0, 2): r"$S(\rho)/N$",
        }

    if data_ref:
        if "freeEnergy" in data_ref:
            ref_specs = [
                (0, 0, data_ref["freeEnergy"] / N_exact, cm.Greys),
                (0, 1, data_ref["energy"] / N_exact, cm.Blues),
                (0, 2, data_ref["entropy"] / N_exact, cm.Oranges),
            ]
            if plot_relative_error is False:
                for row, col, y, y_color in ref_specs:
                    ax = axs[row, col]
                    ax.plot(data_ref["beta"], y, color=y_color(0.8), linestyle="-", label=f"ED($N$={N_exact})")

    beta_min = np.min(data_vqs_list[0]["beta"])
    beta_max = np.max(data_vqs_list[0]["beta"])

    N = data_vqs_list[0]["N"]

    if plot_relative_error is False:
        free_energy_min = np.min(data_vqs_list[0]["FreeEnergy"])
        free_energy_max = np.max(data_vqs_list[0]["FreeEnergy"])
        axs[0, 0].set_ylim([free_energy_min / N - 0.25, free_energy_max / N + 0.25])

    if has_entropy and plot_relative_error is False:
        axs[0, 2].axhline(y=np.log(2), xmin=beta_min - 1, xmax=beta_max + 1, linewidth=1.5, color="brown", label=r"$\ln(2)$")
        axs[0, 2].set_ylim([0, np.log(2) + 0.1])

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        if plot_relative_error:
            # Interpolate data_ref to match beta values in data_vqs
            interp_func_freeEnergy = interp1d(data_ref["beta"], data_ref["freeEnergy"], kind="cubic", fill_value="extrapolate")
            interp_func_energy = interp1d(data_ref["beta"], data_ref["energy"], kind="linear", fill_value="extrapolate")
            interp_func_entropy = interp1d(data_ref["beta"], data_ref["entropy"], kind="linear", fill_value="extrapolate")

            interpolated_ref_freeEnergy = interp_func_freeEnergy(data_vqs["beta"])
            interpolated_ref_energy = interp_func_energy(data_vqs["beta"])
            interpolated_ref_entropy = interp_func_entropy(data_vqs["beta"])

            # Calculate relative error
            relative_error_freeEnergy = np.abs((data_vqs["FreeEnergy"] - interpolated_ref_freeEnergy) / interpolated_ref_freeEnergy)
            relative_error_energy = np.abs((data_vqs["Energy"] - interpolated_ref_energy) / interpolated_ref_energy)
            relative_error_entropy = np.abs((data_vqs["Entropy"] - interpolated_ref_entropy) / interpolated_ref_entropy)

            data_specs = [
                (0, 0, relative_error_freeEnergy, None, cm.Greys),
                (0, 1, relative_error_energy, None, cm.Blues),
                (0, 2, relative_error_entropy, None, cm.Oranges),
            ]

        else:
            try:
                data_specs = [
                    (0, 0, data_vqs["FreeEnergy"] / N, data_vqs["FreeEnergy_err"] / N, cm.Greys),
                    (0, 1, data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues),
                    (0, 2, data_vqs["Entropy"] / N, data_vqs["Entropy_err"] / N, cm.Oranges),
                ]
            except KeyError:
                data_specs = [
                    (0, 0, data_vqs["FreeEnergy"] / N, None, cm.Greys),
                    (0, 1, data_vqs["Energy"] / N, None, cm.Blues),
                    (0, 1, data_vqs["Entropy"] / N, data_vqs["Entropy_err"] / N, cm.Oranges),
                ]

        for row, col, y, yerr, y_color in data_specs:
            ax = axs[row, col]
            if num_curves > 1:
                color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))
            else:
                color = y_color(0.5)

            if y is not None:
                ax.errorbar(data_vqs["beta"], np.real(y), yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}")

            if plot_relative_error:
                # use log scale for y axis
                ax.set_yscale("log")

            ax.set_xlim([0, beta_max + 0.02])
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_labels[(row, col)])
            ax.legend(loc="best")

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.35, hspace=0.3)
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight")


def plotPaper_obs_vs_beta_for_ansatzes(
    data_ref, data_vqs_list, label_ref, label_vqs_list, title_str=None, filename=None, dir_name="DataEval_Beta/Models"
):
    N_exact = int(data_ref["N"])
    num_curves = len(data_vqs_list)

    fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=False)
    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = r"$\beta_R$"
    y_labels = {
        (0, 0): r"$m_x/N$",
        (0, 1): r"$corr_{xx}$",
    }

    beta_min = np.min(data_vqs_list[0]["beta"])
    beta_max = np.max(data_vqs_list[0]["beta"])

    if data_ref:
        keys_ref = ["mx", "corrxx"]
        obs_name_traceless = ["$m_x$", "$corr_{xx}$"]
        data_ref_values = {key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref}

        ref_specs = [
            (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
            (0, 1, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
        ]

        for row, col, y, y_color, obs_name in ref_specs:
            if y is not None:
                ax = axs[row, col]
                if obs_name in obs_name_traceless:
                    if data_ref["beta"][0] < data_ref["beta"][1]:
                        x_data = np.concatenate(([0], data_ref["beta"]))
                        y_data = np.concatenate(([0], y))
                    else:
                        x_data = np.concatenate((data_ref["beta"], [0]))
                        y_data = np.concatenate((y, [0]))
                    ax.plot(x_data, np.real(y_data), color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")
                else:
                    ax.plot(data_ref["beta"], np.real(y), color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        data_specs = [
            (0, 0, data_vqs["mx_tot"] / N, data_vqs.get("mx_tot_err", None) / N, cm.Reds),
            (0, 1, data_vqs["corrxx"] / N, data_vqs.get("corrxx_err", None) / N, cm.Oranges),
        ]

        for row, col, y, yerr, y_color in data_specs:
            ax = axs[row, col]
            if num_curves > 1:
                color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))
            else:
                color = y_color(0.5)

            if y is not None:
                ax.errorbar(data_vqs["beta"], np.real(y), yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}")

            ax.set_xlim([0, beta_max + 0.02])
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_labels[(row, col)])
            # ax.legend(loc="best")

    fig.tight_layout()
    # fig.subplots_adjust(wspace=0.35, hspace=0.3)
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight")


def plotPaper_obs_vs_energy_for_ansatzes(
    data_ref, data_vqs_list, label_ref, label_vqs_list, title_str=None, filename=None, dir_name="DataEval_Beta/Models"
):
    N_exact = int(data_ref["N"])
    num_curves = len(data_vqs_list)

    fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=False)
    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = r"$E/N$"
    y_labels = {
        (0, 0): r"$m_x/N$",
        (0, 1): r"$corr_{xx}$",
    }

    energy_min = np.min(np.real(data_vqs_list[0]["Energy"]))
    energy_max = np.max(np.real(data_vqs_list[0]["Energy"]))

    if data_ref:
        keys_ref = ["mx", "corrxx"]
        data_ref_values = {key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref}

        ref_specs = [
            (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
            (0, 1, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
        ]

        for row, col, y, y_color, obs_name in ref_specs:
            if y is not None:
                ax = axs[row, col]
                x_data = data_ref["energy"]
                y_data = y
                if x_data[1] > x_data[2]:
                    x_data = x_data[::-1]
                    y_data = y_data[::-1]
                x_data = np.append(x_data, 0)
                y_data = np.append(y_data, 0)

                ax.plot(x_data / N_exact, np.real(y_data), color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["Energy"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        data_specs = [
            (0, 0, data_vqs["mx_tot"] / N, data_vqs.get("mx_tot_err", None) / N, cm.Reds),
            (0, 1, data_vqs["corrxx"] / N, data_vqs.get("corrxx_err", None) / N, cm.Oranges),
        ]

        for row, col, y, yerr, y_color in data_specs:
            ax = axs[row, col]
            if num_curves > 1:
                color = y_color(0.4 + 0.6 * (i / (num_curves - 1)))
            else:
                color = y_color(0.5)

            if y is not None:
                ax.errorbar(
                    data_vqs["Energy"] / N, np.real(y), yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}"
                )

            ax.set_xlim([energy_min / N, energy_max / N])
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_labels[(row, col)])
            # ax.legend(loc="best")

    fig.tight_layout()
    # fig.subplots_adjust(wspace=0.35, hspace=0.3)
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight")


def plotPaper_freeEnergy_vs_beta_for_multiple_ansatzes(
    data_ref,
    label_ref,
    data_vqs_list_of_lists,
    label_vqs_list_of_lists,
    ma_name_short_list=None,
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta",
    plot_relative_error=False,
):
    N_exact = int(data_ref["N"])
    # num_curves = len(data_vqs_list)

    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No freeEnergy to plot")
        return None

    # Define color themes for different models
    color_themes = [cm.Greys, cm.Blues, cm.Reds, cm.Greens]  # Add more if needed

    fig, ax = plt.subplots(figsize=FIG_SIZE_11)

    if title_str:
        fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    y_label = r"$\beta F(\rho)/N$" if not plot_relative_error else r"$\delta F(\rho)/ F(\rho)$"

    if data_ref and "freeEnergy" in data_ref and plot_relative_error is False:
        ax.plot(data_ref["beta"], data_ref["freeEnergy"] / N_exact, color=cm.Greys(0.8), linestyle="-", label=f"ED($N$={N_exact})")

    for model_index, (data_vqs_list, label_vqs_list) in enumerate(zip(data_vqs_list_of_lists, label_vqs_list_of_lists)):
        color_theme = color_themes[model_index % len(color_themes)]  # Cycle through color themes

        beta_min = np.min(data_vqs_list[0]["beta"])
        beta_max = np.max(data_vqs_list[0]["beta"])

        for i, data_vqs in enumerate(data_vqs_list):
            if data_vqs is None or len(data_vqs["beta"]) == 0:
                continue

            N = data_vqs["N"]
            vqs_name = label_vqs_list[i]

            color = color_theme(0.4 + 0.6 * (i / (len(data_vqs_list) - 1))) if len(data_vqs_list) > 1 else color_theme(0.5)

            if plot_relative_error:
                # Interpolate data_ref to match beta values in data_vqs
                interp_func_freeEnergy = interp1d(data_ref["beta"], data_ref["freeEnergy"], kind="cubic", fill_value="extrapolate")
                interpolated_ref_freeEnergy = interp_func_freeEnergy(data_vqs["beta"])
                # Calculate relative error
                relative_error_freeEnergy = np.abs((data_vqs["FreeEnergy"] - interpolated_ref_freeEnergy) / interpolated_ref_freeEnergy)
                y = relative_error_freeEnergy
                yerr = None
            else:
                y = data_vqs["FreeEnergy"] / N
                yerr = data_vqs.get("FreeEnergy_err", None) / N if data_vqs.get("FreeEnergy_err", None) is not None else None

            if y is not None:
                ax.errorbar(data_vqs["beta"], np.real(y), yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}")

            if plot_relative_error:
                # use log scale for y axis
                ax.set_yscale("log")
                ax.set_yticks([1e-3, 1e-2, 1e-1])

            ax.set_xlim([0, beta_max + 0.02])
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            # ax.legend(loc="best")

    # Get the current handles and labels from the Axes object
    handles, labels = ax.get_legend_handles_labels()

    # Start position for the legend on the right
    bbox_anchor_x_start = 0.975
    bbox_anchor_y_start = 0.925

    # Loop through each model's data and labels
    for ma_name_short, model_data, model_labels in zip(ma_name_short_list, data_vqs_list_of_lists, label_vqs_list_of_lists):
        # Get the number of entries for the current model
        num_entries = len(model_labels)

        # Create a legend for the current model
        legend = fig.legend(
            handles[:num_entries],
            model_labels,
            loc="upper left",
            bbox_to_anchor=(bbox_anchor_x_start, bbox_anchor_y_start),
            ncol=1,
            fancybox=False,
            shadow=False,
            handlelength=1.5,
            handletextpad=0.0,
            borderaxespad=0.0,
            columnspacing=0.0,
            title=ma_name_short,
        )

        # Remove the handles and labels that were just used
        handles = handles[num_entries:]
        labels = labels[num_entries:]

        # Update the start position for the next legend
        bbox_anchor_y_start -= 0.375  # Adjust this value as needed to fit legends without overlap

    # ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1), title='RBM')
    # fig.subplots_adjust(right=0.75)

    # One-column legend
    # ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1), ncol=1, fancybox=True, shadow=True)
    # ax.legend(
    #     loc='upper left',
    #     bbox_to_anchor=(1.05, 1),
    #     ncol=1,
    #     fancybox=True,
    #     shadow=False,
    #     handlelength=1.5,
    #     handletextpad=0.0,
    #     borderaxespad=0.0,
    #     columnspacing=0.0
    # )

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight")
