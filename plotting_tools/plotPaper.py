import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

from netketx.utils.file_ops import ensure_dir
from netketx.utils.plot_hdf5 import get_value_or_none

key_vqs = {
    "mx": "mx_tot",
    "corrxx": "corrxx",
    "mz": "mz_tot",
    "corrzz": "corrzz",
}

colors_ansatzes = {
    "mx": cm.Reds,
    "corrxx": cm.Oranges,
    "mz": cm.Greens,
    "corrzz": cm.Blues,
}

# labels = {
#     "mx": r"$\langle\sigma_i^x\rangle$",
#     "corrxx": r"$\langle\sigma_i^x\sigma_{i+1}^x\rangle$",
#     "mz": r"$\langle\sigma_i^z\rangle$",
#     "corrzz": r"$\langle\sigma_i^z\sigma_{i+1}^z\rangle$",
# }

# labels = {
#     "mx": r"$\sum_i\langle\sigma_i^x\rangle/N$",
#     "corrxx": r"$\sum_i\langle\sigma_i^x\sigma_{i+1}^x\rangle/N$",
#     "mz": r"$\sum_i\langle\sigma_i^z\rangle/N$",
#     "corrzz": r"$\sum_i\langle\sigma_i^z\sigma_{i+1}^z\rangle/N$",
# }

labels = {
    "mx": r"$M_x$",
    "mz": r"$M_z$",
    "corrxx": r"$C_{xx}$",
    "corrzz": r"$C_{zz}$",
}


dpi = 300
plt.rcParams.update(
    {
        "savefig.dpi": dpi,
        "figure.dpi": dpi,
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "ytick.minor.visible": True,
        # "xtick.minor.visible": True,
        # "xtick.top": True,
        # "ytick.right": True,
        "legend.fontsize": 8,
        "legend.title_fontsize": 8,
        "legend.borderpad": 0.5,
        "legend.handlelength": 1.2,
        "text.usetex": True,
        "font.family": "serif",
        # "lines.markersize": 2.5,
        "lines.markersize": 2.5,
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
height_inches_single_11 = width_inches_single * (4.25 / 5)
height_inches_single_12 = width_inches_single * (4.25 / 10)
height_inches_single_21 = width_inches_single * (7.5 / 10)
height_inches_single_22 = width_inches_single * (7.5 / 10)

height_inches_double_13 = width_inches_double * (4.25 / 15)

# Convert pixel sizes back to inches for matplotlib
FIG_SIZE_11 = (width_inches_single, height_inches_single_11)
FIG_SIZE_12 = (width_inches_single, height_inches_single_12)

FIG_SIZE_13 = (width_inches_double, height_inches_double_13)

FIG_SIZE_21 = (width_inches_single, height_inches_single_21)
FIG_SIZE_22 = (width_inches_single, height_inches_single_22)

# wide figures
FIG_SIZE_11 = (width_inches_double / 3, width_inches_double / 3 * (4.25 / 5))
FIG_SIZE_WIDE_11 = (width_inches_double / 3, width_inches_double / 3 * (4.25 / 5))
FIG_SIZE_WIDE_21 = (width_inches_double / 3, width_inches_double / 3 * (4.25 / 5))


def plot_freeEnergy_vs_variable_for_ansatzes(
    data_ref,
    data_vqs_list,
    label_ref,
    label_vqs_list,
    variable,  # 'beta' or 'energy'
    ma_name_short=None,
    plot_relative_error=False,
    # color_theme=cm.Greys,
    color_themes=(cm.Greys,),
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta",
):
    plt.rcParams.update(
        {
            "savefig.dpi": dpi,
            "figure.dpi": dpi,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.linewidth": 1.0,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "ytick.minor.visible": True,
            # "xtick.minor.visible": True,
            # "xtick.top": True,
            # "ytick.right": True,
            "legend.fontsize": 8 * 0.8,
            "legend.title_fontsize": 8 * 0.8,
            "legend.borderpad": 0.5,
            "legend.handlelength": 0.5,
            "text.usetex": True,
            "font.family": "serif",
            "lines.markersize": 2.5,
            # "lines.markersize": 2,
        }
    )
    # FIG_SIZE_11 = (width_inches_single * 0.8, height_inches_single_11 * 0.8)
    # FIG_SIZE_11 = (width_inches_single * 2/3, height_inches_single_11 * 0.8)
    # FIG_SIZE_11 = (width_inches_single * 2 / 3, 0.618 * width_inches_single * 2 / 3)

    markers = ["o", "P", "s", "^", "D", "v", "*", "X"]

    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No freeEnergy to plot as the reference")
        # return None

    has_free_energy = "FreeEnergy" in data_vqs_list[0]
    if not has_free_energy:
        print("No freeEnergy to plot")
        return

    num_curves = len(data_vqs_list)
    if len(color_themes) == 1:
        color_themes = color_themes * num_curves
        if num_curves > 1:
            color_list = [
                color_themes[i](0.4 + 0.6 * (i / (num_curves - 1)))
                for i in range(num_curves)
            ]
        else:
            color_list = [color_themes[i](0.8) for i in range(num_curves)]
    else:
        assert len(color_themes) == num_curves, (
            "Number of color themes must be equal to number of curves"
        )
        # color_list = [color_themes[i](0.9) for i in range(num_curves)]
        color_list = [color_themes[i](0.8) for i in range(num_curves)]
        # color_list = [color_themes[i](0.5) for i in range(num_curves)]

    N_exact = int(data_ref["N"])
    N = data_vqs_list[0]["N"]
    if N_exact != N:
        print(f"Warning: N={N} != N_exact={N_exact}")
        return

    fig, ax = plt.subplots(figsize=FIG_SIZE_11, dpi=dpi)
    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = r"$\langle H \rangle/N$" if variable == "energy" else r"$\beta_R$"
    y_label = r"$F_R(\rho)/N$" if not plot_relative_error else r"Rel. Err. $F_R(\rho)$"

    var_vqs = "Energy" if variable == "energy" else "beta"
    var_min = np.min(data_vqs_list[0][var_vqs])
    var_max = np.max(data_vqs_list[0][var_vqs])
    var_min = var_min / N if variable == "energy" else var_min
    var_max = var_max / N if variable == "energy" else var_max

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        if plot_relative_error:
            # Interpolate data_ref to match beta values in data_vqs
            interp_func_freeEnergy = interp1d(
                data_ref["beta"],
                data_ref["freeEnergy"],
                kind="cubic",
                fill_value="extrapolate",
            )
            interpolated_ref_freeEnergy = interp_func_freeEnergy(data_vqs["beta"])
            # Calculate relative error
            relative_error_freeEnergy = np.abs(
                (data_vqs["FreeEnergy"] - interpolated_ref_freeEnergy)
                / interpolated_ref_freeEnergy
            )
            y = relative_error_freeEnergy
            yerr = None
        else:
            y = data_vqs["FreeEnergy"] / N
            yerr = (
                data_vqs.get("FreeEnergy_err", None) / N
                if data_vqs.get("FreeEnergy_err", None) is not None
                else None
            )

        color = color_list[i]

        if y is not None:
            x_data = data_vqs[var_vqs]
            x_data = x_data / N if variable == "energy" else x_data
            y_data = np.real(y)
            ax.errorbar(
                x_data,
                y_data,
                yerr=yerr,
                color=color,
                marker=markers[i],
                alpha=0.7,
                linestyle="None",
                label=f"{vqs_name}",
            )

    if data_ref and "freeEnergy" in data_ref and plot_relative_error is False:
        x_data = data_ref[variable]
        x_data = x_data / N_exact if variable == "energy" else x_data
        ax.plot(
            x_data,
            data_ref["freeEnergy"] / N_exact,
            color=cm.Greys(0.6),
            linestyle="-",
            label="Exact",
        )

        free_energy_min = np.min(np.real(data_vqs_list[0]["FreeEnergy"]))
        free_energy_max = np.max(np.real(data_vqs_list[0]["FreeEnergy"]))
        ax.set_ylim([free_energy_min / N - 0.1, free_energy_max / N + 0.05])

    if plot_relative_error:
        ax.set_yscale("log")
        ax.set_yticks([1e-3, 1e-2, 1e-1])

    if variable == "energy":
        ax.set_xlim([var_min - 0.1, var_max + 0.1])
    else:
        ax.set_xlim([var_min - 0.02, var_max + 0.02])
    ax.set_xlabel(x_label, labelpad=0.1)
    ax.set_ylabel(y_label, labelpad=0.1)
    ax.legend(loc="best", frameon=False)

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(
            f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.01
        )


def plot_freeEnergy_vs_beta_for_ansatzes(*args, **kwargs):
    return plot_freeEnergy_vs_variable_for_ansatzes(*args, variable="beta", **kwargs)


def plot_freeEnergy_vs_energy_for_ansatzes(*args, **kwargs):
    return plot_freeEnergy_vs_variable_for_ansatzes(*args, variable="energy", **kwargs)


def plot_freeEnergy_vs_variable_for_multiple_ansatzes(
    data_ref,
    label_ref,
    data_vqs_multiple_lists,
    label_vqs_multiple_lists,
    variable,  # 'beta' or 'energy'
    ma_name_short_list=None,
    title_str=None,
    color_themes=(cm.Blues, cm.Reds, cm.Greys, cm.Greens),
    filename=None,
    dir_name="DataEval_Beta",
    plot_relative_error=False,
):
    N_exact = int(data_ref["N"])
    len(data_vqs_multiple_lists)
    N = data_vqs_multiple_lists[0][0]["N"]
    if N_exact != N:
        print(f"Warning: N={N} != N_exact={N_exact}")
        return

    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No freeEnergy to plot")
        return

    fig, ax = plt.subplots(figsize=FIG_SIZE_11, dpi=dpi)

    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = r"$\langle H \rangle/N$" if variable == "energy" else r"$\beta_R$"
    y_label = r"$F_R(\rho)/N$" if not plot_relative_error else r"Rel. Err. $F_R(\rho)$"

    if data_ref and "freeEnergy" in data_ref and plot_relative_error is False:
        x_data = data_ref[variable]
        x_data = x_data / N_exact if variable == "energy" else x_data
        ax.plot(
            x_data,
            data_ref["freeEnergy"] / N_exact,
            color=cm.Greys(0.6),
            linestyle="-",
            label="Exact",
        )

    if plot_relative_error is False:
        free_energy_min = np.min(np.real(data_vqs_multiple_lists[0][0]["FreeEnergy"]))
        free_energy_max = np.max(np.real(data_vqs_multiple_lists[0][0]["FreeEnergy"]))
        ax.set_ylim([free_energy_min / N - 0.05, free_energy_max / N + 0.05])
        print(
            f"free_energy_min/N = {free_energy_min / N}, free_energy_max/N = {free_energy_max / N}"
        )

    var_vqs = "Energy" if variable == "energy" else "beta"
    var_min = np.min(data_vqs_multiple_lists[0][0][var_vqs])
    var_max = np.max(data_vqs_multiple_lists[0][0][var_vqs])
    var_min = var_min / N if variable == "energy" else var_min
    var_max = var_max / N if variable == "energy" else var_max

    for model_index, (data_vqs_list, label_vqs_list) in enumerate(
        zip(data_vqs_multiple_lists, label_vqs_multiple_lists)
    ):
        color_theme = color_themes[
            model_index % len(color_themes)
        ]  # Cycle through color themes

        for i, data_vqs in enumerate(data_vqs_list):
            if data_vqs is None or len(data_vqs["beta"]) == 0:
                continue

            N = data_vqs["N"]
            vqs_name = label_vqs_list[i]

            color = (
                color_theme(0.4 + 0.6 * (i / (len(data_vqs_list) - 1)))
                if len(data_vqs_list) > 1
                else color_theme(0.5)
            )

            if plot_relative_error:
                # Interpolate data_ref to match beta values in data_vqs
                interp_func_freeEnergy = interp1d(
                    data_ref["beta"],
                    data_ref["freeEnergy"],
                    kind="cubic",
                    fill_value="extrapolate",
                )
                interpolated_ref_freeEnergy = interp_func_freeEnergy(data_vqs["beta"])
                # Calculate relative error
                relative_error_freeEnergy = np.abs(
                    (data_vqs["FreeEnergy"] - interpolated_ref_freeEnergy)
                    / interpolated_ref_freeEnergy
                )
                y = relative_error_freeEnergy
                yerr = None
            else:
                y = data_vqs["FreeEnergy"] / N
                yerr = (
                    data_vqs.get("FreeEnergy_err", None) / N
                    if data_vqs.get("FreeEnergy_err", None) is not None
                    else None
                )

            if y is not None:
                x_data = data_vqs[var_vqs]
                x_data = x_data / N if variable == "energy" else x_data
                # x_data = x_data  if variable == "energy" else x_data
                y_data = np.real(y)
                ax.errorbar(
                    x_data,
                    y_data,
                    yerr=yerr,
                    color=color,
                    marker=markers[i],
                    alpha=0.7,
                    linestyle="None",
                    label=f"{vqs_name}",
                )

            if plot_relative_error:
                # use log scale for y axis
                ax.set_yscale("log")
                ax.set_yticks([1e-3, 1e-2, 1e-1])

            min_free_energy = np.min(np.real(data_vqs["FreeEnergy"]))
            max_free_energy = np.max(np.real(data_vqs["FreeEnergy"]))
            ax.set_ylim([min_free_energy / N - 0.15, max_free_energy / N + 0.05])

    if variable == "energy":
        ax.set_xlim([var_min - 0.05, var_max + 0.1])
    else:
        ax.set_xlim([var_min - 0.02, var_max + 0.02])
    ax.set_xlabel(x_label, labelpad=0.1)
    ax.set_ylabel(y_label, labelpad=0.1)
    ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(
            f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.00
        )


def plot_freeEnergy_vs_beta_for_multiple_ansatzes(*args, **kwargs):
    return plot_freeEnergy_vs_variable_for_multiple_ansatzes(
        *args, variable="beta", **kwargs
    )


def plot_freeEnergy_vs_energy_for_multiple_ansatzes(*args, **kwargs):
    return plot_freeEnergy_vs_variable_for_multiple_ansatzes(
        *args, variable="energy", **kwargs
    )


def plot_freeEnergy_vs_beta_for_multiple_ansatzes_1d(
    data_ref,
    label_ref,
    data_vqs_multiple_lists,
    label_vqs_multiple_lists,
    ma_name_short_list=None,
    title_str=None,
    color_themes=(cm.Blues, cm.Reds, cm.Greys, cm.Greens),
    filename=None,
    dir_name="DataEval_Beta",
    plot_relative_error=False,
):
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 11,
            "axes.labelpad": 2,
            "axes.linewidth": 1.1,
            "legend.title_fontsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    N_exact = int(data_ref["N"])
    num_groups = len(data_vqs_multiple_lists)
    N = data_vqs_multiple_lists[0][0]["N"]
    if N_exact != N:
        print(f"Warning: N={N} != N_exact={N_exact}")
        return

    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No freeEnergy to plot")
        return

    # Define color themes for different models
    # color_themes = [cm.Greys, cm.Blues, cm.Reds, cm.Greens]
    # color_themes = [cm.Blues, cm.Reds, cm.Greys, cm.Greens]

    fig, ax = plt.subplots(figsize=FIG_SIZE_11, dpi=dpi)

    if title_str:
        fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    y_label = r"$F_R(\rho)/N$" if not plot_relative_error else r"Rel. Err. $F_R(\rho)$"

    if data_ref and "freeEnergy" in data_ref and plot_relative_error is False:
        ax.plot(
            data_ref["beta"],
            data_ref["freeEnergy"] / N_exact,
            color=cm.Greys(0.6),
            linestyle="-",
            label="Exact",
        )

        free_energy_min = np.min(np.real(data_vqs_multiple_lists[0][0]["FreeEnergy"]))
        free_energy_max = np.max(np.real(data_vqs_multiple_lists[0][0]["FreeEnergy"]))
        ax.set_ylim(
            [free_energy_min / N_exact - 0.25, free_energy_max / N_exact + 0.25]
        )

    for model_index, (data_vqs_list, label_vqs_list) in enumerate(
        zip(data_vqs_multiple_lists, label_vqs_multiple_lists)
    ):
        color_theme = color_themes[
            model_index % len(color_themes)
        ]  # Cycle through color themes

        beta_max = np.max(data_vqs_list[0]["beta"])

        for i, data_vqs in enumerate(data_vqs_list):
            if data_vqs is None or len(data_vqs["beta"]) == 0:
                continue

            N = data_vqs["N"]
            vqs_name = label_vqs_list[i]

            color = (
                color_theme(0.4 + 0.6 * (i / (len(data_vqs_list) - 1)))
                if len(data_vqs_list) > 1
                else color_theme(0.5)
            )

            if plot_relative_error:
                # Interpolate data_ref to match beta values in data_vqs
                interp_func_freeEnergy = interp1d(
                    data_ref["beta"],
                    data_ref["freeEnergy"],
                    kind="cubic",
                    fill_value="extrapolate",
                )
                interpolated_ref_freeEnergy = interp_func_freeEnergy(data_vqs["beta"])
                # Calculate relative error
                relative_error_freeEnergy = np.abs(
                    (data_vqs["FreeEnergy"] - interpolated_ref_freeEnergy)
                    / interpolated_ref_freeEnergy
                )
                y = relative_error_freeEnergy
                yerr = None
            else:
                y = data_vqs["FreeEnergy"] / N
                yerr = (
                    data_vqs.get("FreeEnergy_err", None) / N
                    if data_vqs.get("FreeEnergy_err", None) is not None
                    else None
                )

            if y is not None:
                ax.errorbar(
                    data_vqs["beta"],
                    np.real(y),
                    yerr=yerr,
                    color=color,
                    marker=markers[i],
                    alpha=0.7,
                    linestyle="None",
                    label=f"{vqs_name}",
                )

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
    if plot_relative_error is False:
        ax.legend(handles=handles[:1], labels=labels[:1], loc="best")
        handles = handles[1:]
        labels = labels[1:]

    # Start position for the legend on the right
    bbox_anchor_x_start = 0.975
    bbox_anchor_y_start = 0.915

    # Loop through each model's data and labels
    for ma_name_short, _model_data, model_labels in zip(
        ma_name_short_list, data_vqs_multiple_lists, label_vqs_multiple_lists
    ):
        # Get the number of entries for the current model
        num_entries = len(model_labels)

        # Create a legend for the current model
        fig.legend(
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
            borderpad=0.3,
            title=ma_name_short,
        )

        # Remove the handles and labels that were just used
        handles = handles[num_entries:]
        labels = labels[num_entries:]

        # Update the start position for the next legend
        if num_groups == 2:
            # bbox_anchor_y_start -= 0.375
            bbox_anchor_y_start -= 0.425
        if num_groups > 2:
            bbox_anchor_y_start -= 0.2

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
        fig.savefig(
            f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.01
        )


def plot_freeEnergy_energy_entropy_vs_beta_for_ansatzes(
    data_ref,
    data_vqs_list,
    label_ref,
    label_vqs_list,
    ma_name_short=None,
    Egs_exact=None,
    plot_relative_error=False,
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta",
    color_themes=(cm.Blues,),
):
    font_size = 9
    plt.rcParams.update(
        {
            "savefig.dpi": dpi,
            "figure.dpi": dpi,
            "font.size": 10,
            "axes.labelsize": font_size,
            "axes.linewidth": 1.0,
            "xtick.labelsize": font_size,
            "ytick.labelsize": font_size,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "ytick.minor.visible": True,
            # "xtick.minor.visible": True,
            # "xtick.top": True,
            # "ytick.right": True,
            "legend.fontsize": 8,
            "legend.title_fontsize": 9,
            "legend.borderpad": 0.4,
            "legend.handlelength": 1.2,
            "text.usetex": True,
            "font.family": "serif",
            "lines.markersize": 2.5,
            # "lines.markersize": 2,
        }
    )

    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No freeEnergy/entropy to plot")
        return

    has_free_energy = "FreeEnergy" in data_vqs_list[0]
    has_entropy = "Entropy" in data_vqs_list[0]

    if not has_free_energy and not has_entropy:
        print("No freeEnergy/entropy to plot")
        return

    num_curves = len(data_vqs_list)
    N_exact = int(data_ref["N"])
    N = data_vqs_list[0]["N"]

    if len(color_themes) == 1:
        color_themes = color_themes * num_curves
        if num_curves > 1:
            color_list = [
                color_themes[i](0.4 + 0.6 * (i / (num_curves - 1)))
                for i in range(num_curves)
            ]
        else:
            color_list = [color_themes[i](0.8) for i in range(num_curves)]
    else:
        assert len(color_themes) == num_curves, (
            "Number of color themes must be equal to number of curves"
        )
        color_list = [color_themes[i](0.9) for i in range(num_curves)]

    if plot_relative_error and N_exact != N:
        print(f"Warning: N={N} != N_exact={N_exact}")
        return

    fig, axs = plt.subplots(1, 3, figsize=FIG_SIZE_13, squeeze=False)
    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = (
        r"$\beta=\beta_R$"
        if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref
        else r"$\beta_R$"
    )

    y_labels = {
        (0, 0): r"Rel. Err. $F_R(\rho)$" if plot_relative_error else r"$F_R(\rho)/N$",
        (0, 1): r"Rel. Err. $\langle H \rangle/N$"
        if plot_relative_error
        else r"$\langle H \rangle/N$",
        (0, 2): r"Rel. Err. $S_2(\rho)$" if plot_relative_error else r"$S_2(\rho)$",
    }

    if data_ref and "freeEnergy" in data_ref:
        exact_color = cm.Greys(0.6)

        ref_specs = [
            (0, 0, data_ref["freeEnergy"] / N_exact),
            (0, 1, data_ref["energy"] / N_exact),
            (0, 2, data_ref["entropy"] / N_exact),
        ]
        if not plot_relative_error:
            for row, col, y in ref_specs:
                ax = axs[row, col]
                ax.plot(
                    data_ref["beta"], y, color=exact_color, linestyle="-", label="Exact"
                )

    beta_min = np.min(data_vqs_list[0]["beta"])
    beta_max = np.max(data_vqs_list[0]["beta"])

    if not plot_relative_error:
        free_energy_min = np.min(data_vqs_list[0]["FreeEnergy"])
        free_energy_max = np.max(data_vqs_list[0]["FreeEnergy"])
        axs[0, 0].set_ylim([free_energy_min / N - 0.25, free_energy_max / N + 0.25])

    if has_entropy and not plot_relative_error:
        y_log2 = np.log(2)
        axs[0, 2].axhline(
            y=y_log2, xmin=beta_min - 1, xmax=beta_max + 1, linewidth=1.5, color="brown"
        )
        axs[0, 2].set_ylim([0, y_log2 + 0.05])
        axs[0, 2].annotate(
            "ln(2)",
            xy=(beta_max, y_log2 - 0.05),
            xytext=(beta_max + 0.02, y_log2 - 0.05),
            horizontalalignment="right",
            verticalalignment="center",
            color="brown",
        )

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        if plot_relative_error:
            # Interpolate data_ref to match beta values in data_vqs
            interp_func_freeEnergy = interp1d(
                data_ref["beta"],
                data_ref["freeEnergy"],
                kind="cubic",
                fill_value="extrapolate",
            )
            interp_func_energy = interp1d(
                data_ref["beta"],
                data_ref["energy"],
                kind="linear",
                fill_value="extrapolate",
            )
            interp_func_entropy = interp1d(
                data_ref["beta"],
                data_ref["entropy"],
                kind="linear",
                fill_value="extrapolate",
            )

            interpolated_ref_freeEnergy = interp_func_freeEnergy(data_vqs["beta"])
            interpolated_ref_energy = interp_func_energy(data_vqs["beta"])
            interpolated_ref_entropy = interp_func_entropy(data_vqs["beta"])

            # Calculate relative error
            relative_error_freeEnergy = np.abs(
                (data_vqs["FreeEnergy"] - interpolated_ref_freeEnergy)
                / interpolated_ref_freeEnergy
            )
            relative_error_energy = np.abs(
                (data_vqs["Energy"] - interpolated_ref_energy) / interpolated_ref_energy
            )
            relative_error_entropy = np.abs(
                (data_vqs["Entropy"] - interpolated_ref_entropy)
                / interpolated_ref_entropy
            )

            data_specs = [
                (0, 0, relative_error_freeEnergy, None, cm.Greys),
                (0, 1, relative_error_energy, None, cm.Blues),
                (0, 2, relative_error_entropy, None, cm.Oranges),
            ]

        else:
            try:
                data_specs = [
                    (
                        0,
                        0,
                        data_vqs["FreeEnergy"] / N,
                        data_vqs["FreeEnergy_err"] / N,
                        cm.Greys,
                    ),
                    (
                        0,
                        1,
                        data_vqs["Energy"] / N,
                        data_vqs["Energy_err"] / N,
                        cm.Blues,
                    ),
                    (
                        0,
                        2,
                        data_vqs["Entropy"] / N,
                        data_vqs["Entropy_err"] / N,
                        cm.Oranges,
                    ),
                ]
            except KeyError:
                data_specs = [
                    (0, 0, data_vqs["FreeEnergy"] / N, None, cm.Greys),
                    (0, 1, data_vqs["Energy"] / N, None, cm.Blues),
                    (
                        0,
                        2,
                        data_vqs["Entropy"] / N,
                        data_vqs["Entropy_err"] / N,
                        cm.Oranges,
                    ),
                ]

        for row, col, y, yerr, _y_color in data_specs:
            ax = axs[row, col]
            color = color_list[i]

            if y is not None:
                ax.errorbar(
                    data_vqs["beta"],
                    np.real(y),
                    yerr=yerr,
                    color=color,
                    marker=markers[i],
                    alpha=0.7,
                    linestyle="None",
                    label=f"{vqs_name}",
                )

            if plot_relative_error:
                # use log scale for y axis
                ax.set_yscale("log")

            ax.set_xlim([0, beta_max + 0.02])
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_labels[(row, col)])
            # ax.legend(loc="best")

    if Egs_exact:
        axs[0, 1].set_title(ma_name_short)
        axs[0, 1].axhline(
            y=Egs_exact / N, xmin=0, xmax=beta_max + 1, linewidth=2, color="black"
        )
        axs[0, 1].annotate(
            "GS",
            xy=(beta_min, Egs_exact / N * 0.925),
            xytext=(beta_min + beta_max * 0.15, Egs_exact / N * 0.925),
            horizontalalignment="right",
            verticalalignment="center",
            color="black",
        )

    # axs[0, 1].legend(loc="best")

    # handles, labels = axs[0, 1].get_legend_handles_labels()
    # axs[0, 1].legend(handles=handles[1:2], labels=labels[1:2], loc="best", frameon=False)

    # After all plotting is done, collect the legend handles and labels
    handles, labels = axs[0, 2].get_legend_handles_labels()

    # Create a single legend for the figure with all the handles and labels
    axs[0, 2].legend(
        handles, labels, loc="upper left", bbox_to_anchor=(1.05, 1), borderaxespad=0.0
    )

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.35)
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(
            f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.01
        )


def plot_obs_vs_variable_for_ansatzes(
    data_ref,
    data_vqs_list,
    label_ref,
    label_vqs_list,
    variable,  # 'beta' or 'energy'
    plot_relative_error=False,
    keys_ref=("mx", "corrxx"),
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta",
    color_themes=(cm.Blues, cm.Reds, cm.Greys, cm.Greens),
    markers=("o", "D", "s", "^", "v", "P", "*", "X"),
    fig_rowcol=(1, 2),
):
    plt.rcParams.update(
        {
            "savefig.dpi": dpi,
            "figure.dpi": dpi,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.linewidth": 1.0,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "ytick.minor.visible": True,
            # "xtick.minor.visible": True,
            # "xtick.top": True,
            # "ytick.right": True,
            "legend.fontsize": 9,
            "legend.title_fontsize": 9,
            "legend.borderpad": 0.1,
            "legend.handlelength": 1.2,
            "text.usetex": True,
            "font.family": "serif",
            "lines.markersize": 2.5,
            # "lines.markersize": 2,
        }
    )

    N_exact = int(data_ref["N"])
    num_curves = len(data_vqs_list)
    if len(color_themes) == 1:
        color_themes = color_themes * num_curves
        if num_curves > 1:
            color_list = [
                color_themes[i](0.4 + 0.6 * (i / (num_curves - 1)))
                for i in range(num_curves)
            ]
        else:
            color_list = [color_themes[i](0.8) for i in range(num_curves)]
    else:
        assert len(color_themes) == num_curves, (
            "Number of color themes must be equal to number of curves"
        )
        color_list = [color_themes[i](0.9) for i in range(num_curves)]

    if fig_rowcol == (1, 2):
        fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=True)
    elif fig_rowcol == (2, 1):
        fig, axs = plt.subplots(2, 1, figsize=FIG_SIZE_WIDE_21, squeeze=True)
    elif fig_rowcol == (1, 3):
        fig, axs = plt.subplots(1, 3, figsize=FIG_SIZE_13, squeeze=True)

    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = r"$\langle H \rangle/N$" if variable == "energy" else r"$\beta_R$"
    y_labels = {
        i: labels[key] if not plot_relative_error else f"Rel. Err. {labels[key]}"
        for i, key in enumerate(keys_ref)
    }

    var_vqs = "Energy" if variable == "energy" else "beta"
    var_min = np.min(data_vqs_list[0][var_vqs])
    var_max = np.max(data_vqs_list[0][var_vqs])

    color_exact = cm.Greys(0.6)

    if data_ref:
        data_ref_values = {
            key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref
        }

        ref_specs = [
            (i, data_ref_values[key], colors_ansatzes[key], labels[key])
            for i, key in enumerate(keys_ref)
        ]

        if not plot_relative_error:
            for idx, y, _y_color, obs_name in ref_specs:
                if y is not None:
                    ax = axs[idx]
                    x_data = data_ref[variable]
                    x_data = x_data / N_exact if variable == "energy" else x_data
                    y_data = np.real(y)
                    if x_data[1] > x_data[2] and variable == "energy":
                        x_data = x_data[::-1]
                        y_data = y_data[::-1]
                    x_data = np.append(x_data, 0)
                    y_data = np.append(y_data, 0)
                    if "J1.0" in filename and obs_name == "$C_{zz}$":
                        y_data = -y_data

                    ax.plot(
                        x_data,
                        y_data,
                        color=color_exact,
                        linestyle="-",
                        label=f"{label_ref}, {obs_name}",
                    )

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs[var_vqs]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        if plot_relative_error:
            interp_funcs = {
                key: interp1d(
                    data_ref[variable],
                    data_ref[key],
                    kind="cubic",
                    fill_value="extrapolate",
                )
                for key in keys_ref
            }
            interpolated_ref_values = {
                key: interp_funcs[key](data_vqs[var_vqs]) for key in keys_ref
            }
            relative_errors = {
                key: np.abs(
                    (data_vqs[key_vqs[key]] - interpolated_ref_values[key])
                    / interpolated_ref_values[key]
                )
                for key in keys_ref
            }

            data_specs = [
                (i, relative_errors[key], None, colors_ansatzes[key])
                for i, key in enumerate(keys_ref)
            ]
        else:
            data_specs = [
                (
                    i,
                    data_vqs[key_vqs[key]] / N,
                    data_vqs.get(f"{key_vqs[key]}_err", None) / N,
                    colors_ansatzes[key],
                )
                for i, key in enumerate(keys_ref)
            ]

        for idx, y, yerr, _y_color in data_specs:
            ax = axs[idx]
            x_data = (
                data_vqs[var_vqs] / N if variable == "energy" else data_vqs[var_vqs]
            )
            x_data = np.real(x_data)
            y_data = np.real(y)
            y_err_data = np.real(yerr) if yerr is not None else None

            # color = y_color(0.4 + 0.6 * (i / (num_curves - 1))) if num_curves > 1 else y_color(0.5)
            color = color_list[i]

            if y is not None:
                if "J1.0" in filename and y_labels[idx] == "$C_{zz}$":
                    y_data = -y_data
                ax.errorbar(
                    x_data,
                    y_data,
                    yerr=y_err_data,
                    color=color,
                    marker=markers[i],
                    alpha=0.7,
                    linestyle="None",
                    label=f"{vqs_name}",
                )

            if plot_relative_error:
                ax.set_yscale("log")
            if variable == "energy":
                ax.set_xlim([var_min / N - 0.05, var_max / N + 0.05])
            else:
                ax.set_xlim([var_min - 0.05, var_max + 0.05])
            if fig_rowcol == (1, 2) or fig_rowcol == (1, 3):
                ax.set_xlabel(x_label, labelpad=0.1)
            ax.set_ylabel(y_labels[idx], labelpad=0.5)

    if fig_rowcol == (2, 1):
        # axs[0].set_xticks([])
        axs[0].set_xticklabels([])
        axs[1].set_xlabel(x_label, labelpad=0.1)

    fig.tight_layout()
    # fig.subplots_adjust(hspace=0.1, wspace=0.5 if plot_relative_error else 0.1)
    fig.subplots_adjust(hspace=0.1, wspace=0.5 if plot_relative_error else 0.3)

    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(
            f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.01
        )


def plot_obs_vs_beta_for_ansatzes(*args, **kwargs):
    return plot_obs_vs_variable_for_ansatzes(*args, variable="beta", **kwargs)


def plot_obs_vs_energy_for_ansatzes(*args, **kwargs):
    return plot_obs_vs_variable_for_ansatzes(*args, variable="energy", **kwargs)


def plot_obs_vs_variable_for_multiple_ansatzes(
    data_ref,
    label_ref,
    data_vqs_multiple_lists,
    label_vqs_multiple_lists,
    variable,
    ma_name_short_list=None,
    plot_relative_error=False,
    keys_ref=("mx", "corrxx"),
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta",
    color_themes=(cm.Blues, cm.Reds, cm.Greys, cm.Greens),
):
    plt.rcParams.update(
        {
            "savefig.dpi": dpi,
            "figure.dpi": dpi,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.linewidth": 1.0,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "ytick.minor.visible": True,
            # "xtick.minor.visible": True,
            # "xtick.top": True,
            # "ytick.right": True,
            "legend.fontsize": 9,
            "legend.title_fontsize": 9,
            "legend.borderpad": 0.1,
            "legend.handlelength": 1.2,
            "text.usetex": True,
            "font.family": "serif",
            # "lines.markersize": 2.5,
            "lines.markersize": 2,
        }
    )

    N_exact = int(data_ref["N"])

    fig, axs = plt.subplots(1, len(keys_ref), figsize=FIG_SIZE_12, squeeze=False)
    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = r"$\langle H \rangle/N$" if variable == "energy" else r"$\beta_R$"
    y_labels = {
        (0, i): labels[key] if not plot_relative_error else f"Rel. Err. {labels[key]}"
        for i, key in enumerate(keys_ref)
    }

    var_vqs = "Energy" if variable == "energy" else "beta"
    var_min = np.min(np.real(data_vqs_multiple_lists[0][0][var_vqs]))
    var_max = np.max(np.real(data_vqs_multiple_lists[0][0][var_vqs]))

    if data_ref:
        data_ref_values = {
            key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref
        }

        ref_specs = [
            (0, i, data_ref_values[key], cm.Greys, labels[key])
            for i, key in enumerate(keys_ref)
        ]

        if plot_relative_error is False:
            for row, col, y, y_color, obs_name in ref_specs:
                if y is not None:
                    ax = axs[row, col]
                    x_data = data_ref[variable]
                    y_data = y
                    if variable == "energy":
                        if x_data[1] > x_data[2]:
                            x_data = x_data[::-1]
                            y_data = y_data[::-1]
                        x_data = np.append(x_data, 0)
                        y_data = np.append(y_data, 0)
                        x_data = x_data / N_exact

                    ax.plot(
                        x_data,
                        np.real(y_data),
                        color=y_color(0.6),
                        linestyle="-",
                        label=f"{label_ref}, {obs_name}",
                    )

    for model_index, (data_vqs_list, label_vqs_list) in enumerate(
        zip(data_vqs_multiple_lists, label_vqs_multiple_lists)
    ):
        color_theme = color_themes[
            model_index % len(color_themes)
        ]  # Cycle through color themes

        for i, data_vqs in enumerate(data_vqs_list):
            if data_vqs is None or len(data_vqs[var_vqs]) == 0:
                continue

            N = data_vqs["N"]
            vqs_name = label_vqs_list[i]

            color = (
                color_theme(0.4 + 0.6 * (i / (len(data_vqs_list) - 1)))
                if len(data_vqs_list) > 1
                else color_theme(0.8)
            )

            if plot_relative_error:
                interp_funcs = {
                    key: interp1d(
                        data_ref[variable],
                        data_ref[key],
                        kind="cubic",
                        fill_value="extrapolate",
                    )
                    for key in keys_ref
                }
                interpolated_ref_values = {
                    key: interp_funcs[key](data_vqs[var_vqs]) for key in keys_ref
                }
                relative_errors = {
                    key: np.abs(
                        (data_vqs[key_vqs[key]] - interpolated_ref_values[key])
                        / interpolated_ref_values[key]
                    )
                    for key in keys_ref
                }

                data_specs = [
                    (0, i, relative_errors[key], None, cm.Reds)
                    for i, key in enumerate(keys_ref)
                ]
            else:
                data_specs = [
                    (
                        0,
                        i,
                        data_vqs[key_vqs[key]] / N,
                        data_vqs.get(f"{key_vqs[key]}_err", None) / N,
                        cm.Reds,
                    )
                    for i, key in enumerate(keys_ref)
                ]

            for row, col, y, y_err, _y_color in data_specs:
                if y is not None:
                    ax = axs[row, col]
                    x_data = (
                        data_vqs[var_vqs] / N
                        if variable == "energy"
                        else data_vqs[var_vqs]
                    )
                    x_data = np.real(x_data)
                    y_data = np.real(y)
                    y_err_data = np.real(y_err) if y_err is not None else None

                    ax.errorbar(
                        x_data,
                        y_data,
                        yerr=y_err_data,
                        color=color,
                        alpha=0.7,
                        marker=markers[i],
                        linestyle="None",
                        label=f"{vqs_name}",
                    )
                    ax.set_xlabel(x_label)
                    ax.set_ylabel(y_labels[(row, col)])

                    if plot_relative_error:
                        ax.set_yscale("log")
                    if variable == "energy":
                        ax.set_xlim([var_min / N - 0.05, var_max / N + 0.05])
                    else:
                        ax.set_xlim([var_min - 0.05, var_max + 0.05])

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.5 if plot_relative_error else 0.4)

    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(
            f"{dir_name}/{filename}.pdf", dpi=dpi, bbox_inches="tight", pad_inches=0.01
        )


def plot_obs_vs_beta_for_multiple_ansatzes(*args, **kwargs):
    return plot_obs_vs_variable_for_multiple_ansatzes(*args, variable="beta", **kwargs)


def plot_obs_vs_energy_for_multiple_ansatzes(*args, **kwargs):
    return plot_obs_vs_variable_for_multiple_ansatzes(
        *args, variable="energy", **kwargs
    )
