import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

from .file_ops import ensure_dir

markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

FIG_SIZE_11 = (5, 4.25)
FIG_SIZE_12 = (10, 4.25)
FIG_SIZE_22 = (10, 7.5)


def get_value_or_none(data, key, divisor):
    return data.get(key, None) / divisor if key in data else None


def plot_entropy_vs_energy(
    data_ref,
    data_vqs,
    label_ref=None,
    label_vqs=None,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="DataEval_BETA",
):
    if data_vqs is None:
        print("No vqs to plot")
        return

    has_entropy = "Entropy" in data_vqs
    if not has_entropy:
        print("No entropy to plot")
        return

    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No entropy to plot")
        return

    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, ax = plt.subplots(figsize=FIG_SIZE_11)

    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = r"$E / N$"
    y_label = r"$S(\rho)/N$"

    if data_ref and "entropy" in data_ref:
        ref_spec = (data_ref["entropy"] / N_exact, cm.Oranges, "Entropy")

        y, y_color, obs_name = ref_spec
        ax.plot(
            data_ref["energy"] / N_exact,
            data_ref["entropy"] / N_exact,
            color=y_color(0.8),
            linestyle="-",
            label=f"{label_ref}, {obs_name}",
        )

    vqs_spec = (
        data_vqs["Entropy"] / N,
        data_vqs["Entropy_err"] / N,
        cm.Oranges,
        "Energy",
    )

    y, yerr, y_color, obs_name = vqs_spec
    if y is not None:
        ax.errorbar(
            data_vqs["Energy"] / N,
            np.real(y),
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
            xmin=np.min(data_vqs["Energy"] / N) - 1,
            xmax=np.max(data_vqs["Energy"] / N) + 2,
            linewidth=1.5,
            color="brown",
            label=r"$\ln(2)$",
        )
        ax.set_ylim([0, np.log(2) + 0.1])

    ax.set_xlim([np.min(data_vqs["Energy"]) / N - 0.02, 0])

    ax.set_ylabel(y_label)
    ax.set_xlabel(x_label)

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_entropy_vs_energy_for_ansatzes(
    data_ref,
    data_vqs_list,
    label_ref,
    label_vqs_list,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta/Models",
):
    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No entropy to plot")
        return

    has_entropy = "Entropy" in data_vqs_list[0]
    if not has_entropy:
        print("No entropy to plot")
        return

    num_curves = len(data_vqs_list)
    N_exact = int(data_ref["N"])

    fig, ax = plt.subplots(figsize=FIG_SIZE_11)
    if title_str:
        fig.suptitle(f"{title_str}")

    x_label = r"$E / N$"
    y_label = r"$\langle S \rangle/N$"

    if data_ref and "entropy" in data_ref:
        y, y_color = (data_ref["entropy"] / N_exact, cm.Oranges)
        ax.plot(
            data_ref["energy"] / N_exact,
            y,
            color=y_color(0.8),
            linestyle="-",
            label=f"{label_ref}",
        )

    beta_min = np.min(data_vqs_list[0]["beta"])
    beta_max = np.max(data_vqs_list[0]["beta"])

    if has_entropy:
        ax.axhline(
            y=np.log(2),
            xmin=beta_min - 1,
            xmax=beta_max + 1,
            linewidth=1.5,
            color="brown",
            label=r"$\ln(2)$",
        )
        ax.set_ylim([0, np.log(2) + 0.1])

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["Energy"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        y, yerr, y_color = (
            data_vqs["Entropy"] / N,
            data_vqs["Entropy_err"] / N,
            cm.Oranges,
        )
        if num_curves > 1:
            color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))
        else:
            color = y_color(0.5)

        if y is not None:
            ax.errorbar(
                data_vqs["Energy"] / N,
                np.real(y),
                yerr=yerr,
                color=color,
                marker=markers[i],
                alpha=0.5,
                linestyle="None",
                label=f"{vqs_name}",
            )

        ax.set_xlim([np.min(data_vqs["Energy"]) / N - 0.02, 0])

    ax.set_ylabel(y_label)
    ax.set_xlabel(x_label)
    ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_freeEnergy_and_entropy_vs_beta(
    data_ref,
    data_vqs,
    label_ref=None,
    label_vqs=None,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="Data_BETA",
):
    if data_vqs is None:
        print("No vqs to plot")
        return

    if "ITensors" in label_ref or "QMC" in label_ref or "Gibbs" in label_ref:
        print("No freeEnergy/entropy to plot")
        return

    has_free_energy = "FreeEnergy" in data_vqs
    has_entropy = "Entropy" in data_vqs

    if not has_free_energy and not has_entropy:
        print("No freeEnergy/entropy to plot")
        return

    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.25), squeeze=False)
    if title_str:
        fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    y_labels = {
        (0, 0): r"$\beta F(\rho)/N$",
        (0, 1): r"$S(\rho)/N$",
    }

    if data_ref and "freeEnergy" in data_ref:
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

    try:
        vqs_specs = [
            (
                0,
                0,
                data_vqs["FreeEnergy"] / N,
                data_vqs["FreeEnergy_err"] / N,
                cm.Greys,
            ),
            (0, 1, data_vqs["Entropy"] / N, data_vqs["Entropy_err"] / N, cm.Oranges),
        ]
    except KeyError:
        vqs_specs = [
            (0, 0, data_vqs["FreeEnergy"] / N, None, cm.Greys),
            (0, 1, data_vqs["Entropy"] / N, data_vqs["Entropy_err"] / N, cm.Oranges),
        ]

    for row, col, y, yerr, y_color in vqs_specs:
        ax = axs[row, col]
        ax.errorbar(
            data_vqs["beta"],
            np.real(y),
            yerr=yerr,
            color=y_color(0.5),
            marker="s",
            alpha=0.5,
            linestyle="None",
            label=f"{label_vqs}",
        )

        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_labels[(row, col)])
        ax.legend(loc="best")

    if has_free_energy:
        free_energy_min = np.min(data_vqs["FreeEnergy"])
        free_energy_max = np.max(data_vqs["FreeEnergy"])
        axs[0, 0].set_ylim([free_energy_min / N - 0.25, free_energy_max / N + 0.25])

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


def plot_freeEnergy_and_entropy_vs_beta_for_ansatzes(
    data_ref,
    data_vqs_list,
    label_ref,
    label_vqs_list,
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta/Models",
):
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

    fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=False)
    if title_str:
        fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    y_labels = {
        (0, 0): r"$\beta F(\rho)/N$",
        (0, 1): r"$S(\rho)/N$",
    }

    if data_ref and "freeEnergy" in data_ref:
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

    beta_min = np.min(data_vqs_list[0]["beta"])
    beta_max = np.max(data_vqs_list[0]["beta"])

    N = data_vqs_list[0]["N"]
    free_energy_min = np.min(data_vqs_list[0]["FreeEnergy"])
    free_energy_max = np.max(data_vqs_list[0]["FreeEnergy"])
    axs[0, 0].set_ylim([free_energy_min / N - 0.25, free_energy_max / N + 0.25])

    if has_entropy:
        axs[0, 1].axhline(
            y=np.log(2),
            xmin=beta_min - 1,
            xmax=beta_max + 1,
            linewidth=1.5,
            color="brown",
            label=r"$\ln(2)$",
        )
        axs[0, 1].set_ylim([0, np.log(2) + 0.1])

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]
        # print(data_vqs.keys())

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
                    data_vqs["Entropy"] / N,
                    data_vqs["Entropy_err"] / N,
                    cm.Oranges,
                ),
            ]
        except KeyError:
            data_specs = [
                (0, 0, data_vqs["FreeEnergy"] / N, None, cm.Greys),
                (
                    0,
                    1,
                    data_vqs["Entropy"] / N,
                    data_vqs["Entropy_err"] / N,
                    cm.Oranges,
                ),
            ]

        for row, col, y, yerr, y_color in data_specs:
            ax = axs[row, col]
            if num_curves > 1:
                color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))
            else:
                color = y_color(0.5)

            if y is not None:
                ax.errorbar(
                    data_vqs["beta"],
                    np.real(y),
                    yerr=yerr,
                    color=color,
                    marker=markers[i],
                    alpha=0.5,
                    linestyle="None",
                    label=f"{vqs_name}",
                )

            ax.set_xlim([0, beta_max + 0.02])
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_labels[(row, col)])
            ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_energy_vs_beta(
    data_ref,
    data_vqs,
    label_ref=None,
    label_vqs=None,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="Data_BETA",
):
    if data_vqs is None:
        print("No vqs to plot")
        return

    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, ax = plt.subplots(figsize=FIG_SIZE_11)
    if title_str:
        fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    vqs_spec = (data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy")
    ref_spec = (data_ref["energy"] / N_exact, cm.Blues, "Energy")

    if data_ref:
        y, y_color, obs_name = ref_spec
        if data_ref["beta"][0] < data_ref["beta"][1]:
            x_data = np.concatenate(([0], data_ref["beta"]))
            y_data = np.concatenate(([0], y))
        else:
            x_data = np.concatenate((data_ref["beta"], [0]))
            y_data = np.concatenate((y, [0]))
        ax.plot(
            x_data,
            y_data,
            color=y_color(0.8),
            linestyle="-",
            label=f"{label_ref}, {obs_name}",
        )

    y, yerr, y_color, obs_name = vqs_spec
    if y is not None:
        ax.errorbar(
            data_vqs["beta"],
            np.real(y),
            yerr=yerr,
            color=y_color(0.5),
            marker="s",
            alpha=0.5,
            linestyle="None",
            label=f"{label_vqs}, {obs_name}",
        )

    ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
    ax.set_ylabel(r"$\langle H \rangle/N$")
    ax.set_xlabel(x_label)

    if Egs_exact is not None:
        ax.axhline(
            y=Egs_exact / N,
            xmin=0,
            xmax=np.max(data_vqs["beta"]) + 1,
            linewidth=2,
            color="black",
            label=f"GS($N$={N})",
        )
    ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_energy_vs_beta_for_ansatzes(
    data_ref,
    data_vqs_list,
    label_ref,
    label_vqs_list,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta/Models",
):
    N_exact = int(data_ref["N"])

    fig, ax = plt.subplots(figsize=FIG_SIZE_11)

    if title_str:
        fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    ref_spec = (data_ref["energy"] / N_exact, cm.Blues, "Energy")

    if data_ref:
        y, y_color, obs_name = ref_spec
        if data_ref["beta"][0] < data_ref["beta"][1]:
            x_data = np.concatenate(([0], data_ref["beta"]))
            y_data = np.concatenate(([0], y))
        else:
            x_data = np.concatenate((data_ref["beta"], [0]))
            y_data = np.concatenate((y, [0]))
        ax.plot(
            x_data,
            y_data,
            color=y_color(0.8),
            linestyle="-",
            label=f"{label_ref}, {obs_name}",
        )

    num_curves = len(data_vqs_list)
    beta_max = np.max(data_vqs_list[0]["beta"])

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        y, yerr, y_color, obs_name = (
            data_vqs["Energy"] / N,
            data_vqs["Energy_err"] / N,
            cm.Blues,
            "Energy",
        )
        if num_curves > 1:
            color = y_color(
                0.3 + 0.7 * (i / (num_curves - 1))
            )  # Gradual color change within [0.3, 1.0] range of colormap
        else:
            color = y_color(0.5)  # Use middle value of colormap when num_curves is 1

        if y is not None:
            ax.errorbar(
                data_vqs["beta"],
                np.real(y),
                yerr=yerr,
                color=color,
                marker=markers[i],
                alpha=0.5,
                linestyle="None",
                label=f"{vqs_name}, {obs_name}",
            )

    if Egs_exact is not None:
        ax.axhline(
            y=Egs_exact / N,
            xmin=0,
            xmax=beta_max + 1,
            linewidth=2,
            color="black",
            label=f"GS($N$={N})",
        )

    ax.set_xlabel(x_label)
    ax.set_xlim([0, beta_max + 0.02])
    ax.set_ylabel(r"$\langle H \rangle/N$")
    ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_obs_vs_beta(
    data_ref,
    data_vqs,
    label_ref=None,
    label_vqs=None,
    title_str=None,
    filename=None,
    dir_name="Data_BETA",
):
    if data_vqs is None:
        print("No data to plot")
        return

    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=False)

    if title_str:
        fig.suptitle(f"{title_str}")

    y_labels = {(0, 0): r"$\langle O \rangle/N$", (0, 1): r"$\langle C \rangle/N$"}
    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_labels = [r"$\beta=\beta_R$"] * 4
    else:
        x_labels = [r"$\beta_R$"] * 4

    keys_vqs = [
        "mx_tot",
        "mx_tot_err",
        "mz_tot",
        "mz_tot_err",
        "corrxx",
        "corrxx_err",
        "corrzz",
        "corrzz_err",
    ]
    keys_ref = ["mx", "mz", "corrxx", "corrzz"]
    obs_name_traceless = ["$m_x$", "$m_z$", "$corr_{zz}$", "$corr_{xx}$"]
    data_vqs_values = {key: get_value_or_none(data_vqs, key, N) for key in keys_vqs}
    data_ref_values = {
        key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref
    }

    data_specs = [
        (
            0,
            0,
            data_vqs_values["mx_tot"],
            data_vqs_values["mx_tot_err"],
            cm.Reds,
            "$m_x$",
        ),
        (
            0,
            0,
            data_vqs_values["mz_tot"],
            data_vqs_values["mz_tot_err"],
            cm.Greens,
            "$m_z$",
        ),
        (
            0,
            1,
            data_vqs_values["corrxx"],
            data_vqs_values["corrxx_err"],
            cm.Oranges,
            "$corr_{xx}$",
        ),
        (
            0,
            1,
            data_vqs_values["corrzz"],
            data_vqs_values["corrzz_err"],
            cm.Purples,
            "$corr_{zz}$",
        ),
    ]

    ref_specs = [
        (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
        (0, 0, data_ref_values["mz"], cm.Greens, "$m_z$"),
        (0, 1, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
        (0, 1, data_ref_values["corrzz"], cm.Purples, "$corr_{zz}$"),
    ]

    if data_ref:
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
                    ax.plot(
                        x_data,
                        np.real(y_data),
                        color=y_color(0.8),
                        linestyle="-",
                        label=f"{label_ref}, {obs_name}",
                    )
                else:
                    ax.plot(
                        data_ref["beta"],
                        y,
                        color=y_color(0.8),
                        linestyle="-",
                        label=f"{label_ref}, {obs_name}",
                    )

    for row, col, y, yerr, y_color, obs_name in data_specs:
        ax = axs[row, col]
        if y is not None:
            ax.errorbar(
                data_vqs["beta"],
                np.real(y),
                yerr=yerr,
                color=y_color(0.5),
                marker="s",
                alpha=0.5,
                linestyle="None",
                label=f"{label_vqs}, {obs_name}",
            )

        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
        ax.set_ylabel(y_labels[(row, col)])
        ax.set_xlabel(x_labels[row])

    ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_obs_vs_beta_for_ansatzes(
    data_ref,
    data_vqs_list,
    label_ref,
    label_vqs_list,
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta/Models",
):
    N_exact = int(data_ref["N"])

    fig, axs = plt.subplots(2, 2, figsize=FIG_SIZE_22, squeeze=False)

    if title_str:
        fig.suptitle(f"{title_str}")

    y_labels = {
        (0, 0): r"$\langle O_x \rangle/N$",
        (0, 1): r"$\langle O_z \rangle/N$",
        (1, 0): r"$\langle C_{xx} \rangle/N$",
        (1, 1): r"$\langle C_{zz} \rangle/N$",
    }
    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_labels = [r"$\beta=\beta_R$"] * 4
    else:
        x_labels = [r"$\beta_R$"] * 4

    if data_ref:
        keys_ref = ["mx", "mz", "corrxx", "corrzz"]
        obs_name_traceless = ["$m_x$", "$m_z$", "$corr_{zz}$", "$corr_{xx}$"]
        data_ref_values = {
            key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref
        }

        ref_specs = [
            (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
            (0, 1, data_ref_values["mz"], cm.Greens, "$m_z$"),
            (1, 0, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_ref_values["corrzz"], cm.Purples, "$corr_{zz}$"),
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
                    ax.plot(
                        x_data,
                        np.real(y_data),
                        color=y_color(0.8),
                        linestyle="-",
                        label=f"{label_ref}, {obs_name}",
                    )
                else:
                    ax.plot(
                        data_ref["beta"],
                        y,
                        color=y_color(0.8),
                        linestyle="-",
                        label=f"{label_ref}, {obs_name}",
                    )

    num_curves = len(data_vqs_list)

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue

        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]

        keys_vqs = [
            "mx_tot",
            "mx_tot_err",
            "mz_tot",
            "mz_tot_err",
            "corrxx",
            "corrxx_err",
            "corrzz",
            "corrzz_err",
        ]
        data_vqs_values = {key: get_value_or_none(data_vqs, key, N) for key in keys_vqs}

        data_specs = [
            (
                0,
                0,
                data_vqs_values["mx_tot"],
                data_vqs_values["mx_tot_err"],
                cm.Reds,
                "$m_x$",
            ),
            (
                0,
                1,
                data_vqs_values["mz_tot"],
                data_vqs_values["mz_tot_err"],
                cm.Greens,
                "$m_z$",
            ),
            (
                1,
                0,
                data_vqs_values["corrxx"],
                data_vqs_values["corrxx_err"],
                cm.Oranges,
                "$corr_{xx}$",
            ),
            (
                1,
                1,
                data_vqs_values["corrzz"],
                data_vqs_values["corrzz_err"],
                cm.Purples,
                "$corr_{zz}$",
            ),
        ]

        for row, col, y, yerr, y_color, obs_name in data_specs:
            if num_curves > 1:
                color = y_color(
                    0.3 + 0.7 * (i / (num_curves - 1))
                )  # Gradual color change within [0.3, 1.0] range of colormap
            else:
                color = y_color(0.5)
            ax = axs[row, col]

            if y is not None:
                ax.errorbar(
                    data_vqs["beta"],
                    np.real(y),
                    yerr=yerr,
                    color=color,
                    marker=markers[i],
                    alpha=0.5,
                    linestyle="None",
                    label=f"{vqs_name}, {obs_name}",
                )

            if i == 0:
                ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
                ax.set_ylabel(y_labels[(row, col)])
                ax.set_xlabel(x_labels[row])
            ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_obs_vs_energy(
    data_ref,
    data_vqs,
    label_ref=None,
    label_vqs=None,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="Data_BETA",
):
    if data_vqs is None:
        print("No data to plot")
        return

    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE_12, squeeze=False)

    if title_str:
        fig.suptitle(f"{title_str}")
    y_labels = {0: r"$\langle O \rangle/N$", 1: r"$\langle C \rangle/N$"}
    x_labels = [r"$E / N$"] * 2

    keys_vqs = [
        "mx_tot",
        "mx_tot_err",
        "mz_tot",
        "mz_tot_err",
        "corrxx",
        "corrxx_err",
        "corrzz",
        "corrzz_err",
    ]
    keys_ref = ["mx", "mz", "corrxx", "corrzz"]
    data_vqs_values = {key: get_value_or_none(data_vqs, key, N) for key in keys_vqs}
    data_ref_values = {
        key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref
    }

    data_specs = [
        (
            0,
            0,
            data_vqs_values["mx_tot"],
            data_vqs_values["mx_tot_err"],
            cm.Reds,
            "$m_x$",
        ),
        (
            0,
            0,
            data_vqs_values["mz_tot"],
            data_vqs_values["mz_tot_err"],
            cm.Greens,
            "$m_z$",
        ),
        (
            0,
            1,
            data_vqs_values["corrxx"],
            data_vqs_values["corrxx_err"],
            cm.Oranges,
            "$corr_{xx}$",
        ),
        (
            0,
            1,
            data_vqs_values["corrzz"],
            data_vqs_values["corrzz_err"],
            cm.Purples,
            "$corr_{zz}$",
        ),
    ]

    ref_specs = [
        (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
        (0, 0, data_ref_values["mz"], cm.Greens, "$m_z$"),
        (0, 1, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
        (0, 1, data_ref_values["corrzz"], cm.Purples, "$corr_{zz}$"),
    ]

    if data_ref:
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
                ax.plot(
                    x_data / N_exact,
                    y_data,
                    color=y_color(0.8),
                    linestyle="-",
                    label=f"{label_ref}, {obs_name}",
                )

    x = data_vqs["Energy"]
    for row, col, y, yerr, y_color, obs_name in data_specs:
        ax = axs[row, col]
        if y is not None:
            ax.errorbar(
                x / N,
                np.real(y),
                yerr=yerr,
                color=y_color(0.5),
                marker="s",
                alpha=0.5,
                linestyle="None",
                label=f"{label_vqs}, {obs_name}",
            )

        ax.set_ylabel(y_labels[col])
        ax.set_xlabel(x_labels[col])
        ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_obs_vs_energy_for_ansatzes(
    data_ref,
    data_vqs_list,
    label_ref,
    label_vqs_list,
    Egs_exact=None,
    title_str=None,
    filename=None,
    dir_name="DataEval_Beta/Models",
):
    N_exact = int(data_ref["N"])

    fig, axs = plt.subplots(2, 2, figsize=FIG_SIZE_22, squeeze=False)

    if title_str:
        fig.suptitle(f"{title_str}")

    y_labels = {
        (0, 0): r"$\langle O_x \rangle/N$",
        (0, 1): r"$\langle O_z \rangle/N$",
        (1, 0): r"$\langle C_{xx} \rangle/N$",
        (1, 1): r"$\langle C_{zz} \rangle/N$",
    }
    x_labels = [r"$E / N$"] * 4

    if data_ref:
        keys_ref = ["mx", "mz", "corrxx", "corrzz"]
        data_ref_values = {
            key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref
        }

        ref_specs = [
            (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
            (0, 1, data_ref_values["mz"], cm.Greens, "$m_z$"),
            (1, 0, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_ref_values["corrzz"], cm.Purples, "$corr_{zz}$"),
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

                ax.plot(
                    x_data / N_exact,
                    np.real(y_data),
                    color=y_color(0.8),
                    linestyle="-",
                    label=f"{label_ref}, {obs_name}",
                )

    num_curves = len(data_vqs_list)

    for i, data_vqs in enumerate(data_vqs_list):
        if data_vqs is None or len(data_vqs["beta"]) == 0:
            continue
        N = data_vqs["N"]
        vqs_name = label_vqs_list[i]
        x = data_vqs["Energy"]

        keys_vqs = [
            "mx_tot",
            "mx_tot_err",
            "mz_tot",
            "mz_tot_err",
            "corrxx",
            "corrxx_err",
            "corrzz",
            "corrzz_err",
        ]
        data_vqs_values = {key: get_value_or_none(data_vqs, key, N) for key in keys_vqs}

        data_specs = [
            (
                0,
                0,
                data_vqs_values["mx_tot"],
                data_vqs_values["mx_tot_err"],
                cm.Reds,
                "$m_x$",
            ),
            (
                0,
                1,
                data_vqs_values["mz_tot"],
                data_vqs_values["mz_tot_err"],
                cm.Greens,
                "$m_z$",
            ),
            (
                1,
                0,
                data_vqs_values["corrxx"],
                data_vqs_values["corrxx_err"],
                cm.Oranges,
                "$corr_{xx}$",
            ),
            (
                1,
                1,
                data_vqs_values["corrzz"],
                data_vqs_values["corrzz_err"],
                cm.Purples,
                "$corr_{zz}$",
            ),
        ]

        for row, col, y, yerr, y_color, obs_name in data_specs:
            if num_curves > 1:
                color = y_color(
                    0.3 + 0.7 * (i / (num_curves - 1))
                )  # Gradual color change within [0.3, 1.0] range of the colormap
            else:
                color = y_color(0.5)
            ax = axs[row, col]
            if y is not None:
                ax.errorbar(
                    x / N,
                    np.real(y),
                    yerr=yerr,
                    color=color,
                    marker=markers[i],
                    alpha=0.5,
                    linestyle="None",
                    label=f"{vqs_name}, {obs_name}",
                )

            ax.set_ylabel(y_labels[(row, col)])
            ax.set_xlabel(x_labels[0])
            ax.legend(loc="best")

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def get_method_details(label_ref):
    if "ED" and "Renyi" in label_ref:
        method_title = "ED(Renyi)"
        method_filename = "EDRenyi"
    elif "ED" and "Gibbs" in label_ref:
        method_title = "ED(Gibbs)"
        method_filename = "EDGibbs"
    elif "ITensors" in label_ref:
        method_title = "ITensors(Gibbs)"
        method_filename = "ITensors"
    elif "QMC" in label_ref:
        method_title = "QMC(Gibbs)"
        method_filename = "QMC"
    else:
        raise ValueError(
            "Invalid method argument. Must be one of ['ED(Renyi)', 'ED(Gibbs)', 'ED(ITensors)', 'ED(QMC)']."
        )
    return method_title, method_filename


def create_methods_comparison_plots(
    ham_name,
    ma_name,
    sa_name,
    op_name,
    data_vqs,
    label_vqs,
    data_ref,
    label_ref,
    Egs_exact=None,
    dir_name="Data_BETA",
):
    if data_vqs is None or len(data_vqs["beta"]) == 0:
        print("No data to plot")
        return

    method_title, method_filename = get_method_details(label_ref)

    title_str_energy = f"{ham_name}\n{method_title} vs {ma_name}(Renyi)\n Energy"
    title_str_obs = f"{ham_name}\n{method_title} vs {ma_name}(Renyi)\n Observables"
    title_str_entropy = f"{ham_name}\n{method_title} vs {ma_name}(Renyi)\n Entropy"
    title_str_free_energy = (
        f"{ham_name}\n{method_title} vs {ma_name}(Renyi)\n FreeEnergy and Entropy"
    )

    filename_base = (
        f"Ham{ham_name}_ModeBETA_Model{ma_name}_Sampler{sa_name}_Optimizer{op_name}"
    )
    filename_energy_beta = f"{filename_base}_EnergyBeta_vs{method_filename}"
    filename_obs_beta = f"{filename_base}_ObsBeta_vs{method_filename}"
    filename_obs_energy = f"{filename_base}_ObsEnergy_vs{method_filename}"
    filename_FreeEnergy_beta = f"{filename_base}_FreeEnergyBeta_vs{method_filename}"
    filename_entropy_energy = f"{filename_base}_EntropyEnergy_vs{method_filename}"

    common_args = {
        "data_ref": data_ref,
        "data_vqs": data_vqs,
        "label_ref": label_ref,
        "label_vqs": label_vqs,
        "dir_name": dir_name,
    }

    plot_energy_vs_beta(
        **common_args,
        Egs_exact=Egs_exact,
        title_str=title_str_energy,
        filename=filename_energy_beta,
    )
    plot_obs_vs_beta(**common_args, title_str=title_str_obs, filename=filename_obs_beta)
    plot_obs_vs_energy(
        **common_args, title_str=title_str_obs, filename=filename_obs_energy
    )
    plot_freeEnergy_and_entropy_vs_beta(
        **common_args,
        title_str=title_str_free_energy,
        filename=filename_FreeEnergy_beta,
    )
    plot_entropy_vs_energy(
        **common_args, title_str=title_str_entropy, filename=filename_entropy_energy
    )


def create_methods_comparison_plots_for_ansatzes(
    ham_name,
    ma_name_short,
    data_vqs_list,
    label_vqs_list,
    data_ref,
    label_ref,
    Egs_exact=None,
    title_str=None,
    dir_name="DataEval_Beta/Models",
):
    num_curves = 0
    for idx in range(len(data_vqs_list)):
        if data_vqs_list[idx] is None:
            break
        if len(data_vqs_list[idx]["beta"]) > 0:
            num_curves += 1

    if num_curves == 0:
        print("No data to plot")
        return
    if num_curves == 1:
        print("Only one vqs is given. Cannot create comparison plots.")
        return

    method_title, method_filename = get_method_details(label_ref)
    if title_str is not None:
        title_str_energy = (
            f"{ham_name}\n{method_title} vs {ma_name_short}(Renyi)\n Energy"
        )
        title_str_obs = (
            f"{ham_name}\n{method_title} vs {ma_name_short}(Renyi)\n Observables"
        )
        title_str_entropy = (
            f"{ham_name}\n{method_title} vs {ma_name_short}(Renyi)\n Entropy"
        )
        title_str_free_energy = f"{ham_name}\n{method_title} vs {ma_name_short}(Renyi)\n FreeEnergy and Entropy"
    else:
        title_str_energy = None
        title_str_obs = None
        title_str_entropy = None
        title_str_free_energy = None

    filename_base = f"Ham{ham_name}_ModeBETA_Model{ma_name_short}"
    filename_energy_beta = f"{filename_base}_EnergyBeta_vs{method_filename}"
    filename_obs_beta = f"{filename_base}_ObsBeta_vs{method_filename}"
    filename_obs_energy = f"{filename_base}_ObsEnergy_vs{method_filename}"
    filename_FreeEnergy_beta = f"{filename_base}_FreeEnergyBeta_vs{method_filename}"
    filename_entropy_energy = f"{filename_base}_EntropyEnergy_vs{method_filename}"

    common_args = {
        "data_ref": data_ref,
        "data_vqs_list": data_vqs_list,
        "label_ref": label_ref,
        "label_vqs_list": label_vqs_list,
        "dir_name": dir_name,
    }

    plot_energy_vs_beta_for_ansatzes(
        **common_args,
        Egs_exact=Egs_exact,
        title_str=title_str_energy,
        filename=filename_energy_beta,
    )

    plot_obs_vs_beta_for_ansatzes(
        **common_args, title_str=title_str_obs, filename=filename_obs_beta
    )
    plot_obs_vs_energy_for_ansatzes(
        **common_args, title_str=title_str_obs, filename=filename_obs_energy
    )

    plot_freeEnergy_and_entropy_vs_beta_for_ansatzes(
        **common_args,
        title_str=title_str_free_energy,
        filename=filename_FreeEnergy_beta,
    )
    plot_entropy_vs_energy_for_ansatzes(
        **common_args, title_str=title_str_entropy, filename=filename_entropy_energy
    )
