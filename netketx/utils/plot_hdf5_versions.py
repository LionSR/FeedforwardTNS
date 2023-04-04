import numpy as np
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


def plot_obs_vs_beta_hdf5(data_exact, data_vqs, label_exact=None, label_vqs=None, Egs_exact=None, title_str=None, filename_saveto=None):
    N = data_vqs["N"]
    N_exact = int(data_exact["N"])

    if label_vqs is None:
        label_vqs = data_vqs["name"]

    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5), squeeze=False)

    fig.suptitle(f"{title_str}")
    sub_titles = {(0, 0): r"$\langle H \rangle/N$", (1, 0): r"$\langle O \rangle/N$", (1, 1): r"$\langle C \rangle/N$"}
    if "ITensors" in label_exact:
        x_labels = [r"$\beta=\beta_R$"] * 4
    else:
        x_labels = [r"$\beta_R$"] * 4

    data_specs = [
        (0, 0, data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy"),
        (1, 0, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds, "$m_x$"),
        (1, 0, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens, "$m_z$"),
        (1, 1, data_vqs["corrxx"] / N, data_vqs["corrxx_err"] / N, cm.Oranges, "$corr_{xx}$"),
        (1, 1, data_vqs["corrzz"] / N, data_vqs["corrzz_err"] / N, cm.Purples, "$corr_{zz}$"),
    ]

    exact_specs = [
        (0, 0, data_exact["energy"] / N_exact, cm.Blues, "Energy"),
        (1, 0, data_exact["mx"] / N_exact, cm.Reds, "$m_x$"),
        (1, 0, data_exact["mz"] / N_exact, cm.Greens, "$m_z$"),
        (1, 1, data_exact["corrxx"] / N_exact, cm.Oranges, "$corr_{xx}$"),
        (1, 1, data_exact["corrzz"] / N_exact, cm.Purples, "$corr_{zz}$"),
    ]

    if data_exact:
        for row, col, y, y_color, obs_name in exact_specs:
            ax = axs[row, col]
            ax.plot(data_exact["beta"], y, color=y_color(0.8), linestyle="-", label=f"{label_exact}, {obs_name}")

    for row, col, y, yerr, y_color, obs_name in data_specs:
        ax = axs[row, col]
        if y is not None:
            ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=f"{label_vqs}, {obs_name}")

        ax.set_xlim([0, np.max(data_vqs["beta"])])
        ax.set_ylabel(sub_titles[(row, col)])
        ax.set_xlabel(x_labels[row])
        ax.legend(loc="best")

    if Egs_exact is not None:
        axs[0, 0].axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")

    axs[0, 1].axis("off")

    fig.tight_layout()
    if filename_saveto:
        fig.savefig(f"Results/{filename_saveto}.pdf")


def plot_obs_vs_beta_hdf5_all(data_exact, data_vqs_args, label_exact, label_vqs_args, Egs_exact=None, title_str=None, filename_saveto=None):
    N_exact = int(data_exact["N"])

    fig, axs = plt.subplots(3, 2, figsize=(10, 11), squeeze=False)
    fig.suptitle(f"{title_str}")

    sub_titles = {
        (0, 0): r"$\langle H \rangle/N$",
        (1, 0): r"$\langle O_x \rangle/N$",
        (1, 1): r"$\langle O_z \rangle/N$",
        (2, 0): r"$\langle C_{xx} \rangle/N$",
        (2, 1): r"$\langle C_{zz} \rangle/N$",
    }
    if "ITensors" in label_exact:
        x_labels = [r"$\beta=\beta_R$"] * 5
    else:
        x_labels = [r"$\beta_R$"] * 5

    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

    if data_exact:
        exact_specs = [
            (0, 0, data_exact["energy"] / N_exact, cm.Blues, "Energy"),
            (1, 0, data_exact["mx"] / N_exact, cm.Reds, "$m_x$"),
            (1, 1, data_exact["mz"] / N_exact, cm.Greens, "$m_z$"),
            (2, 0, data_exact["corrxx"] / N_exact, cm.Oranges, "$corr_{xx}$"),
            (2, 1, data_exact["corrzz"] / N_exact, cm.Purples, "$corr_{zz}$"),
        ]

        for row, col, y, y_color, obs_name in exact_specs:
            ax = axs[row, col]
            ax.plot(data_exact["beta"], y, color=y_color(0.8), linestyle="-", label=f"{label_exact}, {obs_name}")

    num_curves = len(data_vqs_args)

    for i, data_vqs in enumerate(data_vqs_args):
        N = data_vqs["N"]
        vqs_name = label_vqs_args[i]

        data_specs = [
            (0, 0, data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy"),
            (1, 0, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds, "$m_x$"),
            (1, 1, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens, "$m_z$"),
            (2, 0, data_vqs["corrxx"] / N, data_vqs["corrxx_err"] / N, cm.Oranges, "$corr_{xx}$"),
            (2, 1, data_vqs["corrzz"] / N, data_vqs["corrzz_err"] / N, cm.Purples, "$corr_{zz}$"),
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

    if Egs_exact is not None:
        axs[0, 0].axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")

    axs[0, 1].axis("off")

    fig.tight_layout()
    if filename_saveto:
        fig.savefig(f"ResultsAll/{filename_saveto}.pdf")

        # def plot_obs_vs_energy_hdf5(data_exact, data_vqs, label_exact=None, label_vqs=None, Egs_exact=None, title_str=None, filename_saveto=None):
        #     N = data_vqs["N"]
        #     N_exact = int(data_exact["N"])

        #     if label_vqs is None:
        #         label_vqs = data_vqs["name"]

        #     fig, axs = plt.subplots(2, 2, figsize=(10, 7.5), squeeze=False)

        #     fig.suptitle(f"{title_str}")
        #     sub_titles = {(0, 0): r"$\langle H \rangle/N$", (1, 0): r"$\langle O \rangle/N$", (1, 1): r"$\langle C \rangle/N$"}
        #     x_labels = [r"$E / N$"] * 4

        #     data_specs = [
        #         (0, 0, data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy"),
        #         (1, 0, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds, "$m_x$"),
        #         (1, 0, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens, "$m_z$"),
        #         (1, 1, data_vqs["corrxx"] / N, data_vqs["corrxx_err"] / N, cm.Oranges, "$corr_{xx}$"),
        #         (1, 1, data_vqs["corrzz"] / N, data_vqs["corrzz_err"] / N, cm.Purples, "$corr_{zz}$"),
        #     ]

        #     exact_specs = [
        #         (0, 0, data_exact["energy"] / N_exact, cm.Blues, "Energy"),
        #         (1, 0, data_exact["mx"] / N_exact, cm.Reds, "$m_x$"),
        #         (1, 0, data_exact["mz"] / N_exact, cm.Greens, "$m_z$"),
        #         (1, 1, data_exact["corrxx"] / N_exact, cm.Oranges, "$corr_{xx}$"),
        #         (1, 1, data_exact["corrzz"] / N_exact, cm.Purples, "$corr_{zz}$"),
        #     ]

        #     if data_exact:
        #         for row, col, y, y_color, obs_name in exact_specs:
        #             ax = axs[row, col]
        #             ax.plot(data_exact["energy"] / N_exact, y, color=y_color(0.8), linestyle="-", label=f"{label_exact}, {obs_name}")

        #     for row, col, y, yerr, y_color, obs_name in data_specs:
        #         ax = axs[row, col]
        #         if y is not None:
        #             ax.errorbar(data_vqs["Energy"] / N, y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=f"{label_vqs}, {obs_name}")

        #         ax.set_ylabel(sub_titles[(row, col)])
        #         ax.set_xlabel(x_labels[row])
        #         ax.legend(loc="best")

        #     axs[0, 1].axis("off")

        #     fig.tight_layout()
        #     if filename_saveto:
        #         fig.savefig(f"Results/{filename_saveto}.pdf")

        # def plot_obs_vs_energy_hdf5_all(data_exact, data_vqs_args, label_exact, label_vqs_args, Egs_exact=None, title_str=None, filename_saveto=None):
        #     N_exact = int(data_exact["N"])

        #     fig, axs = plt.subplots(3, 2, figsize=(10, 11), squeeze=False)
        #     fig.suptitle(f"{title_str}")

        #     sub_titles = {(0, 0): r"$\langle H \rangle/N$", (1, 0): r"$\langle O_x \rangle/N$", (1, 1): r"$\langle O_z \rangle/N$", (2, 0): r"$\langle C_{xx} \rangle/N$", (2, 1): r"$\langle C_{zz} \rangle/N$"}
        #     x_labels = [r"$E / N$"] * 5

        #     markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

        #     if data_exact:
        #         exact_specs = [
        #             (0, 0, data_exact["energy"] / N_exact, cm.Blues, "Energy"),
        #             (1, 0, data_exact["mx"] / N_exact, cm.Reds, "$m_x$"),
        #             (1, 1, data_exact["mz"] / N_exact, cm.Greens, "$m_z$"),
        #             (2, 0, data_exact["corrxx"] / N_exact, cm.Oranges, "$corr_{xx}$"),
        #             (2, 1, data_exact["corrzz"] / N_exact, cm.Purples, "$corr_{zz}$"),
        #         ]

        #         for row, col, y, y_color, obs_name in exact_specs:
        #             ax = axs[row, col]
        #             ax.plot(data_exact["energy"] / N_exact, y, color=y_color(0.8), linestyle="-", label=f"{label_exact}, {obs_name}")

        #     num_curves = len(data_vqs_args)

        #     for i, data_vqs in enumerate(data_vqs_args):
        #         N = data_vqs["N"]
        #         vqs_name = label_vqs_args[i]

        #         data_specs = [
        #             (0, 0, data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues, "Energy"),
        #             (1, 0, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds, "$m_x$"),
        #             (1, 1, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens, "$m_z$"),
        #             (2, 0, data_vqs["corrxx"] / N, data_vqs["corrxx_err"] / N, cm.Oranges, "$corr_{xx}$"),
        #             (2, 1, data_vqs["corrzz"] / N, data_vqs["corrzz_err"] / N, cm.Purples, "$corr_{zz}$"),
        #         ]

        #         for row, col, y, yerr, y_color, obs_name in data_specs:
        #             color = y_color(0.3 + 0.7 * (i / (num_curves - 1)))  # Gradual color change within [0.3, 1.0] range of the colormap
        #             ax = axs[row, col]
        #             if y is not None:
        #                 ax.errorbar(data_vqs["Energy"] / N, y, yerr=yerr, color=color, marker=markers[i], alpha=0.5, linestyle="None", label=f"{vqs_name}, {obs_name}")

        #             ax.set_ylabel(sub_titles[(row, col)])
        #             ax.set_xlabel(x_labels[0])
        #             ax.legend(loc="best")

        #     if Egs_exact is not None:
        #         axs[0, 0].axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_exact["energy"]) / N_exact + 1, linewidth=2, color="black", label=f"GS($N$={N_exact})")

        #     axs[0, 1].axis("off")

        #     fig.tight_layout()
        #     if filename_saveto:
        #         fig.savefig(f"ResultsAll/{filename_saveto}.pdf")

        # def plot_obs_vs_beta_hdf5(data_vqs, data_exact, Egs_exact, title_str=None, filename_saveto=None):
        #     N = data_vqs["N"]
        #     N_exact = int(data_exact["N"])
        #     vqs_name = data_vqs["name"]

        #     has_free_energy = "FreeEnergy" in data_vqs
        #     has_entropy = "Entropy" in data_vqs

        #     if has_free_energy or has_entropy:
        #         fig, axs = plt.subplots(2, 2, figsize=(10, 6))
        #     else:
        #         fig, axs = plt.subplots(1, 2, figsize=(10, 4.25), squeeze=False)

        #     fig.suptitle(f"{title_str}")
        #     sub_titles = {(0, 0): r"$\langle H \rangle/N$", (0, 1): r"$\langle O \rangle/N$", (1, 0): r"$\beta F(\rho)/N$", (1, 1): r"$S(\rho)/N$"}
        #     x_labels = [r"$\beta_R$"] * 4

        #     data_specs = [
        #         (0, 0, data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues),
        #         (0, 1, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds),
        #         (0, 1, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens),
        #     ]

        #     if has_free_energy:
        #         data_specs.append((1, 0, data_vqs["FreeEnergy"] / N, None, cm.Greys))

        #     if has_entropy:
        #         data_specs.append((1, 1, data_vqs["Entropy"] / N, data_vqs["Entropy_err"] / N, cm.Oranges))

        #     exact_specs = [
        #         (0, 0, data_exact["energy"] / N_exact, cm.Blues),
        #         (0, 1, data_exact["mx"] / N_exact, cm.Reds),
        #         (0, 1, data_exact["mz"] / N_exact, cm.Greens),
        #     ]
        #     if has_free_energy:
        #         exact_specs.append((1, 0, data_exact["freeEnergy"] / N_exact, cm.Greys))
        #     if has_entropy:
        #         exact_specs.append((1, 1, data_exact["entropy"] / N_exact, cm.Oranges))

        #     if data_exact:
        #         for row, col, y, y_color in exact_specs:
        #             ax = axs[row, col]
        #             ax.plot(data_exact["beta"], y, color=y_color(0.8), linestyle="-", label=f"ED($N$={N_exact})")

        #     for row, col, y, yerr, y_color in data_specs:
        #         ax = axs[row, col]
        #         if y is not None:
        #             ax.errorbar(data_vqs["beta"], y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=vqs_name)

        #         ax.set_xlim([0, np.max(data_vqs["beta"])])
        #         ax.set_ylabel(sub_titles[(row, col)])
        #         ax.set_xlabel(x_labels[row])
        #         ax.legend(loc="best")

        #     if Egs_exact is not None:
        #         axs[0, 0].axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["beta"]) + 1, linewidth=2, color="black", label=f"GS($N$={N})")

        #     if has_free_energy:
        #         min_free_energy = np.min(data_vqs["FreeEnergy"])
        #         max_free_energy = np.max(data_vqs["FreeEnergy"])
        #         axs[1, 0].set_ylim([min_free_energy / N - 0.25, max_free_energy / N + 0.25])

        #     if has_entropy:
        #         axs[1, 1].axhline(
        #             y=np.log(2), xmin=np.min(data_vqs["beta"]) - 1, xmax=np.max(data_vqs["beta"]) + 1, linewidth=1.5, color="brown", label=f"$\ln(2)$"
        #         )
        #         axs[1, 1].set_ylim([0, np.log(2) + 0.1])

        #     fig.tight_layout()
        #     if filename_saveto:
        fig.savefig(f"ResultFigs/{filename_saveto}.pdf")


# def plot_obs_vs_energy_hdf5(data_vqs, data_exact, Egs_exact, title_str=None, filename_saveto=None):
#     N = data_vqs["N"]
#     N_exact = int(data_exact["N"])
#     vqs_name = data_vqs["name"]

#     has_free_energy = "FreeEnergy" in data_vqs
#     has_entropy = "Entropy" in data_vqs

#     if has_free_energy or has_entropy:
#         fig, axs = plt.subplots(2, 2, figsize=(10, 6))
#     else:
#         fig, axs = plt.subplots(1, 2, figsize=(10, 4.25), squeeze=False)

#     fig.suptitle(f"{title_str}")
#     sub_titles = {(0, 0): r"$\langle H \rangle/N$", (0, 1): r"$\langle O \rangle/N$", (1, 0): r"$\beta F(\rho)/N$", (1, 1): r"$S(\rho)/N$"}
#     x_labels = [r"$E / N$"] * 4  # Update the x-axis label to Energy

#     data_specs = [
#         (0, 0, data_vqs["Energy"] / N, data_vqs["Energy_err"] / N, cm.Blues),
#         (0, 1, data_vqs["mx_tot"] / N, data_vqs["mx_tot_err"] / N, cm.Reds),
#         (0, 1, data_vqs["mz_tot"] / N, data_vqs["mz_tot_err"] / N, cm.Greens),
#     ]

#     if has_free_energy:
#         data_specs.append((1, 0, data_vqs["FreeEnergy"] / N, None, cm.Greys))

#     if has_entropy:
#         data_specs.append((1, 1, data_vqs["Entropy"] / N, data_vqs["Entropy_err"] / N, cm.Oranges))

#     exact_specs = [
#         (0, 0, data_exact["energy"] / N_exact, cm.Blues),
#         (0, 1, data_exact["mx"] / N_exact, cm.Reds),
#         (0, 1, data_exact["mz"] / N_exact, cm.Greens),
#     ]
#     if has_free_energy:
#         exact_specs.append((1, 0, data_exact["freeEnergy"] / N_exact, cm.Greys))
#     if has_entropy:
#         exact_specs.append((1, 1, data_exact["entropy"] / N_exact, cm.Oranges))

#     if data_exact:
#         for row, col, y, y_color in exact_specs:
#             ax = axs[row, col]
#             ax.plot(data_exact["energy"] / N_exact, y, color=y_color(0.8), linestyle="-", label=f"ED($N$={N_exact})")

#     for row, col, y, yerr, y_color in data_specs:
#         ax = axs[row, col]
#         if y is not None:
#             ax.errorbar(data_vqs["Energy"] / N, y, yerr=yerr, color=y_color(0.5), marker="s", alpha=0.5, linestyle="None", label=vqs_name)

#         # ax.set_xlim([0, np.max(data_vqs["Energy"]) / N])
#         ax.set_ylabel(sub_titles[(row, col)])
#         ax.set_xlabel(x_labels[row])
#         ax.legend(loc="best")

#     # if Egs_exact is not None:
#         # axs[0, 0].axhline(y=Egs_exact / N, xmin=0, xmax=np.max(data_vqs["Energy"]) / N + 1, linewidth=2, color="black", label=f"GS($N$={N})")

#     if has_free_energy:
#         min_free_energy = np.min(data_vqs["FreeEnergy"])
#         max_free_energy = np.max(data_vqs["FreeEnergy"])
#         axs[1, 0].set_ylim([min_free_energy / N - 0.25, max_free_energy / N + 0.25])

#     if has_entropy:
#         axs[1, 1].axhline(
#             y=np.log(2), xmin=np.min(data_vqs["Energy"]) / N - 1, xmax=np.max(data_vqs["Energy"]) / N + 1, linewidth=1.5, color="brown", label=f"$\ln(2)$"
#         )
#         axs[1, 1].set_ylim([0, np.log(2) + 0.1])

#     fig.tight_layout()
#     if filename_saveto:
#         fig.savefig(f"ResultFigs/{filename_saveto}.pdf")
