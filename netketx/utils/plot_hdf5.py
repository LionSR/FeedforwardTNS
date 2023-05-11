import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from .file_ops import ensure_dir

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


def get_value_or_none(data, key, divisor):
    return data.get(key, None) / divisor if key in data else None


def plot_energy_vs_beta_hdf5(data_ref, data_vqs, label_ref=None, label_vqs=None, Egs_exact=None, title_str=None, filename_saveto=None):
    if data_vqs is None:
        print("No data to plot")
        return None

    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, ax = plt.subplots(figsize=(5, 4.25))

    fig.suptitle(f"{title_str}")
    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    vqs_spec = (data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy")
    exact_spec = (data_ref["energy"] / N_exact, cm.Blues, "Energy")

    if data_ref:
        y, y_color, obs_name = exact_spec
        if data_ref["beta"][0] < data_ref["beta"][1]:
            x_data = np.concatenate(([0], data_ref["beta"]))
            y_data = np.concatenate(([0], y))
        else:
            x_data = np.concatenate((data_ref["beta"], [0]))
            y_data = np.concatenate((y, [0]))
        ax.plot(x_data, y_data, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    y, yerr, y_color, obs_name = vqs_spec
    if y is not None:
        ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=f"{label_vqs}, {obs_name}")

    ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
    ax.set_ylabel(r"$\langle H \rangle/N$")
    ax.set_xlabel(x_label)

    if Egs_exact is not None:
        ax.axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")
    ax.legend(loc="best")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"Results/{filename_saveto}.pdf")
        fig.savefig(f"Results/{filename_saveto}.pdf")


def plot_energy_vs_beta_hdf5_all(data_ref, data_vqs_args, label_ref, label_vqs_args, Egs_exact=None, title_str=None, filename_saveto=None):    
    N_exact = int(data_ref["N"])

    fig, ax = plt.subplots(figsize=(5, 4.25))
    fig.suptitle(f"{title_str}")

    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_label = r"$\beta=\beta_R$"
    else:
        x_label = r"$\beta_R$"

    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    exact_spec = (data_ref["energy"] / N_exact, cm.Blues, "Energy")

    if data_ref:
        y, y_color, obs_name = exact_spec
        if data_ref["beta"][0] < data_ref["beta"][1]:
            x_data = np.concatenate(([0], data_ref["beta"]))
            y_data = np.concatenate(([0], y))
        else:
            x_data = np.concatenate((data_ref["beta"], [0]))
            y_data = np.concatenate((y, [0]))
        ax.plot(x_data, y_data, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    num_curves = len(data_vqs_args)

    for i, data_vqs in enumerate(data_vqs_args):
        N = data_vqs["N"]
        vqs_name = label_vqs_args[i]

        y, yerr, y_color, obs_name = (data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy")
        if num_curves > 1:
            color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))  # Gradual color change within [0.3, 1.0] range of colormap
        else:
            color = y_color(0.5)  # Use middle value of colormap when num_curves is 1

        if y is not None:
            ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}, {obs_name}")

        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
        ax.set_ylabel(r"$\langle H \rangle/N$")
        ax.set_xlabel(x_label)

    if Egs_exact is not None:
        ax.axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")
    ax.legend(loc="best")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"ResultsAll/{filename_saveto}.pdf")
        fig.savefig(f"ResultsAll/{filename_saveto}.pdf")


def plot_obs_vs_beta_hdf5(data_ref, data_vqs, label_ref=None, label_vqs=None, Egs_exact=None, title_str=None, filename_saveto=None):
    if data_vqs is None:
        print("No data to plot")
        return None


    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.25), squeeze=False)

    fig.suptitle(f"{title_str}")

    sub_titles = {(0, 0): r"$\langle O \rangle/N$", (0, 1): r"$\langle C \rangle/N$"}
    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_labels = [r"$\beta=\beta_R$"] * 4
    else:
        x_labels = [r"$\beta_R$"] * 4

    keys_vqs = ["mx_tot", "mx_tot_err", "mz_tot", "mz_tot_err", "corrxx", "corrxx_err", "corrzz", "corrzz_err"]
    keys_ref = ["mx", "mz", "corrxx", "corrzz"]
    obs_name_traceless = ["$m_x$", "$m_z$", "$corr_{zz}$", "$corr_{xx}$"]
    data_vqs_values = {key: get_value_or_none(data_vqs, key, N) for key in keys_vqs}
    data_ref_values = {key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref}

    data_specs = [
        (0, 0, data_vqs_values["mx_tot"], data_vqs_values["mx_tot_err"], cm.Reds, "$m_x$"),
        (0, 0, data_vqs_values["mz_tot"], data_vqs_values["mz_tot_err"], cm.Greens, "$m_z$"),
        (0, 1, data_vqs_values["corrxx"], data_vqs_values["corrxx_err"], cm.Oranges, "$corr_{xx}$"),
        (0, 1, data_vqs_values["corrzz"], data_vqs_values["corrzz_err"], cm.Purples, "$corr_{zz}$"),
    ]

    exact_specs = [
        (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
        (0, 0, data_ref_values["mz"], cm.Greens, "$m_z$"),
        (0, 1, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
        (0, 1, data_ref_values["corrzz"], cm.Purples, "$corr_{zz}$"),
    ]

    if data_ref:
        for row, col, y, y_color, obs_name in exact_specs:
            if y is not None:
                ax = axs[row, col]
                if obs_name in obs_name_traceless:
                    if data_ref["beta"][0] < data_ref["beta"][1]:
                        x_data = np.concatenate(([0], data_ref["beta"]))
                        y_data = np.concatenate(([0], y))
                    else:
                        x_data = np.concatenate((data_ref["beta"], [0]))
                        y_data = np.concatenate((y, [0]))
                    ax.plot(x_data, y_data, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")
                else:
                    ax.plot(data_ref["beta"], y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    for row, col, y, yerr, y_color, obs_name in data_specs:
        ax = axs[row, col]
        if y is not None:
            ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=f"{label_vqs}, {obs_name}")

        ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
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
    if "ITensors" in label_ref or "Gibbs" in label_ref or "QMC" in label_ref:
        x_labels = [r"$\beta=\beta_R$"] * 4
    else:
        x_labels = [r"$\beta_R$"] * 4

    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

    if data_ref:
        keys_ref = ["mx", "mz", "corrxx", "corrzz"]
        obs_name_traceless = ["$m_x$", "$m_z$", "$corr_{zz}$", "$corr_{xx}$"]
        data_ref_values = {key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref}

        exact_specs = [
            (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
            (0, 1, data_ref_values["mz"], cm.Greens, "$m_z$"),
            (1, 0, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_ref_values["corrzz"], cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, y_color, obs_name in exact_specs:
            if y is not None:
                ax = axs[row, col]
                if obs_name in obs_name_traceless:
                    if data_ref["beta"][0] < data_ref["beta"][1]:
                        x_data = np.concatenate(([0], data_ref["beta"]))
                        y_data = np.concatenate(([0], y))
                    else:
                        x_data = np.concatenate((data_ref["beta"], [0]))
                        y_data = np.concatenate((y, [0]))
                    ax.plot(x_data, y_data, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")
                else:
                    ax.plot(data_ref["beta"], y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    num_curves = len(data_vqs_args)

    for i, data_vqs in enumerate(data_vqs_args):
        N = data_vqs["N"]
        vqs_name = label_vqs_args[i]

        keys_vqs = ["mx_tot", "mx_tot_err", "mz_tot", "mz_tot_err", "corrxx", "corrxx_err", "corrzz", "corrzz_err"]
        data_vqs_values = {key: get_value_or_none(data_vqs, key, N) for key in keys_vqs}

        data_specs = [
            (0, 0, data_vqs_values["mx_tot"], data_vqs_values["mx_tot_err"], cm.Reds, "$m_x$"),
            (0, 1, data_vqs_values["mz_tot"], data_vqs_values["mz_tot_err"], cm.Greens, "$m_z$"),
            (1, 0, data_vqs_values["corrxx"], data_vqs_values["corrxx_err"], cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_vqs_values["corrzz"], data_vqs_values["corrzz_err"], cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, yerr, y_color, obs_name in data_specs:
            if num_curves > 1:
                color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))  # Gradual color change within [0.3, 1.0] range of colormap
            else:
                color = y_color(0.5)
            ax = axs[row, col]

            if y is not None:
                ax.errorbar(
                    data_vqs["beta"], y, yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}, {obs_name}"
                )

            ax.set_xlim([0, np.max(data_vqs["beta"]) + 0.02])
            ax.set_ylabel(sub_titles[(row, col)])
            ax.set_xlabel(x_labels[row])
            ax.legend(loc="best")

    fig.tight_layout()
    if filename_saveto:
        ensure_dir(f"ResultsAll/{filename_saveto}.pdf")
        fig.savefig(f"ResultsAll/{filename_saveto}.pdf")


def plot_obs_vs_energy_hdf5(data_ref, data_vqs, label_ref=None, label_vqs=None, Egs_exact=None, title_str=None, filename_saveto=None):
    if data_vqs is None:
        print("No data to plot")
        return None


    N = data_vqs["N"]
    N_exact = int(data_ref["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.25), squeeze=False)

    fig.suptitle(f"{title_str}")
    sub_titles = {0: r"$\langle O \rangle/N$", 1: r"$\langle C \rangle/N$"}
    x_labels = [r"$E / N$"] * 2

    keys_vqs = ["mx_tot", "mx_tot_err", "mz_tot", "mz_tot_err", "corrxx", "corrxx_err", "corrzz", "corrzz_err"]
    keys_ref = ["mx", "mz", "corrxx", "corrzz"]
    data_vqs_values = {key: get_value_or_none(data_vqs, key, N) for key in keys_vqs}
    data_ref_values = {key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref}

    data_specs = [
        (0, 0, data_vqs_values["mx_tot"], data_vqs_values["mx_tot_err"], cm.Reds, "$m_x$"),
        (0, 0, data_vqs_values["mz_tot"], data_vqs_values["mz_tot_err"], cm.Greens, "$m_z$"),
        (0, 1, data_vqs_values["corrxx"], data_vqs_values["corrxx_err"], cm.Oranges, "$corr_{xx}$"),
        (0, 1, data_vqs_values["corrzz"], data_vqs_values["corrzz_err"], cm.Purples, "$corr_{zz}$"),
    ]

    exact_specs = [
        (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
        (0, 0, data_ref_values["mz"], cm.Greens, "$m_z$"),
        (0, 1, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
        (0, 1, data_ref_values["corrzz"], cm.Purples, "$corr_{zz}$"),
    ]

    if data_ref:
        for row, col, y, y_color, obs_name in exact_specs:
            if y is not None:
                ax = axs[row, col]
                if data_ref["energy"][0] < data_ref["energy"][1]:
                    x_data = np.concatenate((data_ref["energy"], [0]))
                    y_data = np.concatenate((y, [0]))
                else:
                    x_data = np.concatenate(([0], data_ref["energy"]))
                    y_data = np.concatenate(([0], y))
                ax.plot(x_data / N_exact, y_data, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")
                # ax.plot(data_ref["energy"] / N_exact, y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    for row, col, y, yerr, y_color, obs_name in data_specs:
        ax = axs[row, col]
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
        keys_ref = ["mx", "mz", "corrxx", "corrzz"]
        data_ref_values = {key: get_value_or_none(data_ref, key, N_exact) for key in keys_ref}

        exact_specs = [
            (0, 0, data_ref_values["mx"], cm.Reds, "$m_x$"),
            (0, 1, data_ref_values["mz"], cm.Greens, "$m_z$"),
            (1, 0, data_ref_values["corrxx"], cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_ref_values["corrzz"], cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, y_color, obs_name in exact_specs:
            if y is not None:
                ax = axs[row, col]
                if data_ref["energy"][0] < data_ref["energy"][1]:
                    x_data = np.concatenate((data_ref["energy"], [0]))
                    y_data = np.concatenate((y, [0]))
                else:
                    x_data = np.concatenate(([0], data_ref["energy"]))
                    y_data = np.concatenate(([0], y))

                ax.plot(x_data / N_exact, y_data, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")
                # ax.plot(data_ref["energy"] / N_exact, y, color=y_color(0.8), linestyle="-", label=f"{label_ref}, {obs_name}")

    num_curves = len(data_vqs_args)

    for i, data_vqs in enumerate(data_vqs_args):
        N = data_vqs["N"]
        vqs_name = label_vqs_args[i]

        keys_vqs = ["mx_tot", "mx_tot_err", "mz_tot", "mz_tot_err", "corrxx", "corrxx_err", "corrzz", "corrzz_err"]
        data_vqs_values = {key: get_value_or_none(data_vqs, key, N) for key in keys_vqs}

        data_specs = [
            (0, 0, data_vqs_values["mx_tot"], data_vqs_values["mx_tot_err"], cm.Reds, "$m_x$"),
            (0, 1, data_vqs_values["mz_tot"], data_vqs_values["mz_tot_err"], cm.Greens, "$m_z$"),
            (1, 0, data_vqs_values["corrxx"], data_vqs_values["corrxx_err"], cm.Oranges, "$corr_{xx}$"),
            (1, 1, data_vqs_values["corrzz"], data_vqs_values["corrzz_err"], cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, yerr, y_color, obs_name in data_specs:
            if num_curves > 1:
                color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))  # Gradual color change within [0.3, 1.0] range of the colormap
            else:
                color = y_color(0.5)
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


def create_methods_comparison_plots(ham_name, ma_name_vqs, op_name_vqs, data_vqs, label_vqs, data_ref, label_ref, Egs_exact=None):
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
        raise ValueError("Invalid method argument. Must be one of ['ED(Renyi)', 'ED(Gibbs)', 'ED(ITensors)', 'ED(QMC)'].")

    title_str_base_energy = f"{ham_name}\n{method_title} vs {ma_name_vqs}(Renyi)\n Energy"
    title_str_base_obs = f"{ham_name}\n{method_title} vs {ma_name_vqs}(Renyi)\n Observables"
    filename_base_energy = f"Ham{ham_name}_BETAenergy_{method_filename}vs{ma_name_vqs}_Optimizer{op_name_vqs}"
    filename_base_obs = f"Ham{ham_name}_BETAobs_{method_filename}vs{ma_name_vqs}_Optimizer{op_name_vqs}"
    filename_base_energy_obs = f"Ham{ham_name}_ENERGYobs_{method_filename}vs{ma_name_vqs}_Optimizer{op_name_vqs}"

    # Energy vs beta
    plot_energy_vs_beta_hdf5(
        data_ref, data_vqs, label_ref, label_vqs, Egs_exact, title_str=title_str_base_energy, filename_saveto=filename_base_energy
    )

    # Observables vs beta
    plot_obs_vs_beta_hdf5(data_ref, data_vqs, label_ref, label_vqs, Egs_exact, title_str=title_str_base_obs, filename_saveto=filename_base_obs)

    # Observables vs energy
    plot_obs_vs_energy_hdf5(
        data_ref, data_vqs, label_ref, label_vqs, Egs_exact, title_str=title_str_base_obs, filename_saveto=filename_base_energy_obs
    )


def create_methods_comparison_plots_all(ham_name, ma_name_short_vqs, data_vqs_list, label_vqs_list, data_ref, label_ref, Egs_exact=None):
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
        raise ValueError("Invalid method argument. Must be one of ['ED(Renyi)', 'ED(Gibbs)', 'ED(ITensors)', 'ED(QMC)'].")

    title_str_base_energy = f"{ham_name}\n{method_title} vs {ma_name_short_vqs}(Renyi)\n Energy"
    title_str_base_obs = f"{ham_name}\n{method_title} vs {ma_name_short_vqs}(Renyi)\n Observables"
    filename_base_energy = f"Ham{ham_name}_BETAenergy_{method_filename}vs{ma_name_short_vqs}"
    filename_base_obs = f"Ham{ham_name}_BETAobs_{method_filename}vs{ma_name_short_vqs}"
    filename_base_energy_obs = f"Ham{ham_name}_ENERGYobs_{method_filename}vs{ma_name_short_vqs}"

    num_curves = 0
    for idx in range(len(data_vqs_list)):
        if data_vqs_list[idx] is None:
            break
        if len(data_vqs_list[idx]["beta"]) > 0:
            num_curves += 1
    if num_curves == 1:
        print("Only one vqs is given. Cannot create comparison plots.")
        return None

    # Energy vs beta
    plot_energy_vs_beta_hdf5_all(
        data_ref, data_vqs_list, label_ref, label_vqs_list, Egs_exact, title_str=title_str_base_energy, filename_saveto=filename_base_energy
    )

    # Observables vs beta
    plot_obs_vs_beta_hdf5_all(
        data_ref, data_vqs_list, label_ref, label_vqs_list, Egs_exact, title_str=title_str_base_obs, filename_saveto=filename_base_obs
    )

    # Observables vs energy
    plot_obs_vs_energy_hdf5_all(
        data_ref, data_vqs_list, label_ref, label_vqs_list, Egs_exact, title_str=title_str_base_obs, filename_saveto=filename_base_energy_obs
    )
