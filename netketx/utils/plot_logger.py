import matplotlib.pyplot as plt

from .file_ops import ensure_dir

FIG_SIZE_13 = (10, 3.75)


def plot_logger_energy(
    logs,
    labels,
    title=None,
    Egs=None,
    N=None,
    ylim=None,
    filename=None,
    dir_name="Figs",
):
    """
    Plot the energy or energy density of a logger.
    """

    logs = logs if isinstance(logs, (list, tuple)) else [logs]
    labels = labels if isinstance(labels, (list, tuple)) else [labels]

    fig, ax = plt.subplots()
    if title:
        ax.set_title(title)

    for log, log_name in zip(logs, labels):
        energy, energy_err = log.data["Energy"].Mean.real, log.data["Energy"].Sigma
        if N:
            energy, energy_err = energy / N, energy_err / N
        ax.errorbar(log.data["Energy"].iters, energy, yerr=energy_err, label=log_name)

    if Egs:
        if N:
            Egs /= N
        ax.axhline(
            y=Egs,
            xmin=0,
            xmax=log.data["Energy"].iters[-1],
            linewidth=2,
            color="k",
            label="Exact GS",
        )

    if ylim:
        ax.set_ylim(ylim)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Energy Density" if N else "Energy")
    ax.legend(frameon=False)
    fig.tight_layout()

    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")


def plot_logger_renyi(
    logs,
    labels,
    title=None,
    Egs=None,
    N=None,
    ylim=None,
    filename=None,
    dir_name="Figs",
):
    """
    Plot the free energy, energy, and entropy (or their density) of a logger.
    """
    logs = logs if isinstance(logs, (list, tuple)) else [logs]
    labels = labels if isinstance(labels, (list, tuple)) else [labels]

    fig, axs = plt.subplots(1, 3, figsize=FIG_SIZE_13)
    if title:
        fig.suptitle(title)

    for log, log_name in zip(logs, labels):
        energy, energy_err = log.data["Energy"].Mean.real, log.data["Energy"].Sigma
        if N:
            energy, energy_err = energy / N, energy_err / N

        plot_data = [
            (log.data["FreeEnergy"].iters, log.data["FreeEnergy"]["value"], None),
            (log.data["Energy"].iters, energy, energy_err),
            (
                log.data["Entropy"].iters,
                log.data["Entropy"].Mean.real,
                log.data["Entropy"].Sigma,
            ),
        ]

        for i, (x, y, yerr) in enumerate(plot_data):
            axs[i].errorbar(x, y, yerr=yerr, label=log_name)

    for i, label in enumerate(["FreeEnergy", "Energy", "Entropy"]):
        ax = axs[i]
        ax.set_xlabel("Iterations")
        ax.set_ylabel(label + (" Density" if N and label == "Energy" else ""))
        ax.legend(frameon=False)

    if Egs:
        if N:
            Egs /= N
        axs[1].axhline(
            y=Egs,
            xmin=0,
            xmax=log.data["Energy"].iters[-1],
            linewidth=2,
            color="k",
            label="GS",
        )
    if ylim:
        ax.set_ylim(ylim)

    fig.tight_layout()
    if filename:
        ensure_dir(f"{dir_name}/{filename}.pdf")
        fig.savefig(f"{dir_name}/{filename}.pdf")
