import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from .load_state import ensure_dir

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


def plot_energy_vs_beta_hdf5(data_ref, data_vqs, label_ref=None, label_vqs=None, Egs_exact=None, title_str=None, filename_saveto=None):
    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, ax = plt.subplots(figsize=(5, 4.25))

    fig.suptitle(f"{title_str}")
    if "ITensors" in label_ref or "Gibbs" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    vqs_spec = (data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy")
    exact_spec = (data_ref["energy"] / N_exact, cm.Blues, "Energy")

    if data_ref:
        y, y_color, obs_name = exact_spec
        ax.plot(data_ref["beta"], y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    y, yerr, y_color, obs_name = vqs_spec
    if y is not None:
        ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=f"{label_vqs}, {obs_name}")

    ax.set_xlim([0, np.max(data_vqs["beta"])])
    ax.set_ylabel(r"$\langle H \rangle/N$")
    ax.set_xlabel(x_label)
    ax.legend(loc="best")

    if Egs_exact is not None:
        ax.axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"Results/{filename_saveto}.pdf")
        fig.savefig(f"Results/{filename_saveto}.pdf")


def plot_energy_vs_beta_hdf5_all(data_ref, data_vqs_args, label_ref, label_vqs_args, Egs_exact=None, title_str=None, filename_saveto=None):
    N_exact = int(data_ref["N"])

    fig, ax = plt.subplots(figsize=(5, 4.25))
    fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

    if data_ref:
        y, y_color, obs_name = data_ref["energy"] / N_exact, cm.Blues, "Energy"
        ax.plot(data_ref["beta"], y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    num_curves = len(data_vqs_args)

    for i, data_vqs in enumerate(data_vqs_args):
        N = data_vqs["N"]
        vqs_name = label_vqs_args[i]

        y, yerr, y_color, obs_name = data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy"
        color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))  # Gradual color change within [0.3, 1.0] range of colormap

        if y is not None:
            ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}, {obs_name}")

        ax.set_xlim([0, np.max(data_vqs["beta"])])
        ax.set_ylabel(r"$\langle H \rangle/N$")
        ax.set_xlabel(x_label)
        ax.legend(loc="best")

    if Egs_exact is not None:
        ax.axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"ResultsAll/{filename_saveto}.pdf")
        fig.savefig(f"ResultsAll/{filename_saveto}.pdf")


def plot_obs_vs_beta_hdf5(data_ref, data_vqs, label_ref=None, label_vqs=None, Egs_exact=None, title_str=None, filename_saveto=None):
    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.25), squeeze=False)

    fig.suptitle(f"{title_str}")

    sub_titles = {(0, 0): r"$\langle O \rangle/N$", (0, 1): r"$\langle C \rangle/N$"}
    if "ITensors" in label_ref or "Gibbs" in label_ref:
        x_labels = [r"$\beta=\beta_R$"] * 4
    else:
        x_labels = [r"$\beta_R$"] * 4

    data_specs = [
        (0, 0, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds, "$m_x$"),
        (0, 0, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens, "$m_z$"),
        (0, 1, data_vqs["corrxx"] / N, data_vqs["corrxx_err"] / N, cm.Oranges, "$corr_{xx}$"),
        (0, 1, data_vqs["corrzz"] / N, data_vqs["corrzz_err"] / N, cm.Purples, "$corr_{zz}$"),
    ]

    exact_specs = [
        (0, 0, data_ref["mx"] / N_exact, cm.Reds, "$m_x$"),
        (0, 0, data_ref["mz"] / N_exact, cm.Greens, "$m_z$"),
        (0, 1, data_ref["corrxx"] / N_exact, cm.Oranges, "$corr_{xx}$"),
        (0, 1, data_ref["corrzz"] / N_exact, cm.Purples, "$corr_{zz}$"),
    ]

    if data_ref:
        for row, col, y, y_color, obs_name in exact_specs:
            ax = axs[row, col]
            ax.plot(data_ref["beta"], y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    for row, col, y, yerr, y_color, obs_name in data_specs:
        ax = axs[row, col]
        if y is not None:
            ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=f"{label_vqs}, {obs_name}")

        ax.set_xlim([0, np.max(data_vqs["beta"])])
        ax.set_ylabel(sub_titles[(row, col)])
        ax.set_xlabel(x_labels[row])
        ax.legend(loc="best")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"Results/{filename_saveto}.pdf")
        fig.savefig(f"Results/{filename_saveto}.pdf")


def plot_obs_vs_beta_hdf5_all(data_ref, data_vqs_args, label_ref, label_vqs_args, Egs_exact=None, title_str=None, filename_saveto=None):
    N_exact = int(data_ref["N"])

    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5), squeeze=False)
    fig.suptitle(f"{title_str}")

    sub_titles = {
        (0, 0): r"$\langle O_x \rangle/N$",
        (0, 1): r"$\langle O_z \rangle/N$",
        (1, 0): r"$\langle C_{xx} \rangle/N$",
        (1, 1): r"$\langle C_{zz} \rangle/N$",
    }
    if "ITensors" in label_ref or "Gibbs" in label_ref:
        x_labels = [r"$\beta=\beta_R$"] * 4
    else:
        x_labels = [r"$\beta_R$"] * 4

    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

    if data_ref:
        exact_specs = [
            (0, 0, data_ref["mx"] / N_exact, cm.Reds, "$m_x$"),
            (0, 1, data_ref["mz"] / N_exact, cm.Greens, "$m_z$"),
            (1, 0, data_ref["corrxx"] / N_exact, cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_ref["corrzz"] / N_exact, cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, y_color, obs_name in exact_specs:
            ax = axs[row, col]
            ax.plot(data_ref["beta"], y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    num_curves = len(data_vqs_args)

    for i, data_vqs in enumerate(data_vqs_args):
        N = data_vqs["N"]
        vqs_name = label_vqs_args[i]

        data_specs = [
            (0, 0, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds, "$m_x$"),
            (0, 1, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens, "$m_z$"),
            (1, 0, data_vqs["corrxx"] / N, data_vqs["corrxx_err"] / N, cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_vqs["corrzz"] / N, data_vqs["corrzz_err"] / N, cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, yerr, y_color, obs_name in data_specs:
            color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))  # Gradual color change within [0.3, 1.0] range of colormap
            ax = axs[row, col]

            if y is not None:
                ax.errorbar(
                    data_vqs["beta"], y, yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}, {obs_name}"
                )

            ax.set_xlim([0, np.max(data_vqs["beta"])])
            ax.set_ylabel(sub_titles[(row, col)])
            ax.set_xlabel(x_labels[row])
            ax.legend(loc="best")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"ResultsAll/{filename_saveto}.pdf")
        fig.savefig(f"ResultsAll/{filename_saveto}.pdf")


def plot_obs_vs_energy_hdf5(data_ref, data_vqs, label_ref=None, label_vqs=None, Egs_exact=None, title_str=None, filename_saveto=None):
    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.25), squeeze=False)

    fig.suptitle(f"{title_str}")
    sub_titles = {0: r"$\langle O \rangle/N$", 1: r"$\langle C \rangle/N$"}
    x_labels = [r"$E / N$"] * 2

    data_specs = [
        (0, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds, "$m_x$"),
        (0, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens, "$m_z$"),
        (1, data_vqs["corrxx"] / N, data_vqs["corrxx_err"] / N, cm.Oranges, "$corr_{xx}$"),
        (1, data_vqs["corrzz"] / N, data_vqs["corrzz_err"] / N, cm.Purples, "$corr_{zz}$"),
    ]

    exact_specs = [
        (0, data_ref["mx"] / N_exact, cm.Reds, "$m_x$"),
        (0, data_ref["mz"] / N_exact, cm.Greens, "$m_z$"),
        (1, data_ref["corrxx"] / N_exact, cm.Oranges, "$corr_{xx}$"),
        (1, data_ref["corrzz"] / N_exact, cm.Purples, "$corr_{zz}$"),
    ]

    if data_ref:
        for col, y, y_color, obs_name in exact_specs:
            ax = axs[0, col]
            ax.plot(data_ref["energy"] / N_exact, y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    for col, y, yerr, y_color, obs_name in data_specs:
        ax = axs[0, col]
        if y is not None:
            ax.errorbar(
                data_vqs["Energy"] / N, y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=f"{label_vqs}, {obs_name}"
            )

        ax.set_ylabel(sub_titles[col])
        ax.set_xlabel(x_labels[col])
        ax.legend(loc="best")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"Results/{filename_saveto}.pdf")
        fig.savefig(f"Results/{filename_saveto}.pdf")


def plot_obs_vs_energy_hdf5_all(data_ref, data_vqs_args, label_ref, label_vqs_args, Egs_exact=None, title_str=None, filename_saveto=None):
    N_exact = int(data_ref["N"])

    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5), squeeze=False)
    fig.suptitle(f"{title_str}")

    sub_titles = {
        (0, 0): r"$\langle O_x \rangle/N$",
        (0, 1): r"$\langle O_z \rangle/N$",
        (1, 0): r"$\langle C_{xx} \rangle/N$",
        (1, 1): r"$\langle C_{zz} \rangle/N$",
    }
    x_labels = [r"$E / N$"] * 5

    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

    if data_ref:
        exact_specs = [
            (0, 0, data_ref["mx"] / N_exact, cm.Reds, "$m_x$"),
            (0, 1, data_ref["mz"] / N_exact, cm.Greens, "$m_z$"),
            (1, 0, data_ref["corrxx"] / N_exact, cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_ref["corrzz"] / N_exact, cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, y_color, obs_name in exact_specs:
            ax = axs[row, col]
            ax.plot(data_ref["energy"] / N_exact, y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    num_curves = len(data_vqs_args)

    for i, data_vqs in enumerate(data_vqs_args):
        N = data_vqs["N"]
        vqs_name = label_vqs_args[i]

        data_specs = [
            (0, 0, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds, "$m_x$"),
            (0, 1, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens, "$m_z$"),
            (1, 0, data_vqs["corrxx"] / N, data_vqs["corrxx_err"] / N, cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_vqs["corrzz"] / N, data_vqs["corrzz_err"] / N, cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, yerr, y_color, obs_name in data_specs:
            color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))  # Gradual color change within [0.3, 1.0] range of the colormap
            ax = axs[row, col]
            if y is not None:
                ax.errorbar(
                    data_vqs["Energy"] / N, y, yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}, {obs_name}"
                )

            ax.set_ylabel(sub_titles[(row, col)])
            ax.set_xlabel(x_labels[0])
            ax.legend(loc="best")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"ResultsAll/{filename_saveto}.pdf")
        fig.savefig(f"ResultsAll/{filename_saveto}.pdf")
