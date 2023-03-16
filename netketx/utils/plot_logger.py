import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "savefig.dpi": 300,
    "figure.dpi": 300,
    "font.size": 12,
    "legend.fontsize": 10,
    "font.family": "serif",
    "lines.markersize": 4,
})


def plot_logger_energy(*log_args, title=None, Egs=None):
    """
    Plot the energy of a logger.
    """

    plt.figure()
    if title is not None:
        plt.title(title)
    for log, log_name in log_args:
        plt.errorbar(
            log.data["Energy"].iters,
            log.data["Energy"].Mean.real,
            yerr=log.data["Energy"].Sigma,
            label=log_name,
        )

    if Egs is not None:
        plt.axhline(
            y=Egs,
            xmin=0,
            xmax=log.data["Energy"].iters[-1],
            linewidth=2,
            color="k",
            label="Exact GS",
        )

    plt.xlabel("Iterations")
    plt.ylabel("Energy")
    plt.legend(frameon=False)
    plt.tight_layout()


def plot_logger_renyi(*log_args, title=None, Egs=None):
    """
    Plot the free enegry of a logger.
    """
    plt.figure()
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))

    if title is not None:
        plt.suptitle(title)

    for log, log_name in log_args:
        axs[0].errorbar(
            log.data["FreeEnergy(Beta)"].iters,
            log.data["FreeEnergy(Beta)"]["value"],
            label=log_name,
        )
        try:
            axs[1].errorbar(
                log.data["energy"].iters,
                log.data["energy"].Mean.real,
                yerr=log.data["energy"].Sigma,
                label=log_name,
            )
        except:
            axs[1].errorbar(
                log.data["Energy"].iters,
                log.data["Energy"].Mean.real,
                yerr=log.data["Energy"].Sigma,
                label=log_name,
            )
        axs[2].errorbar(
            log.data["Entropy"].iters,
            log.data["Entropy"].Mean.real,
            yerr=log.data["Entropy"].Sigma,
            label=log_name,
        )

    ax = axs[0]
    ax.set_xlabel("Iterations")
    ax.set_ylabel("FreeEnergy(Beta)")
    ax.legend(frameon=False)

    ax = axs[1]
    if Egs is not None:
        plt.axhline(
            y=Egs,
            xmin=0,
            xmax=log.data["energy"].iters[-1],
            linewidth=2,
            color="k",
            label="GS",
        )
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Energy")
    ax.legend(frameon=False)

    ax = axs[2]
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Entropy")
    ax.legend(frameon=False)

    plt.tight_layout()
