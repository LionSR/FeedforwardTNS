import numpy as np
import json, time
import matplotlib.pyplot as plt

def plot_logger_energy(log, log_name, Egs=None):
    plt.figure()
    plt.errorbar(log.data["Energy"].iters, log.data["Energy"].Mean.real, yerr=log.data["Energy"].Sigma,label=log_name)
    if Egs is not None:
        plt.axhline(y=Egs, xmin=0, xmax=log.data["Energy"].iters[-1], linewidth=2, color="k", label="Exact GS")
        
    plt.xlabel("Iterations")
    plt.ylabel("Energy")
    plt.legend(frameon=False)
    plt.tight_layout()

def plot_logger_energy(log1, log_name1, log2, log_name2, Egs=None, title=None):
    plt.figure()
    if title is not None:
        plt.title(title)

    plt.errorbar(log1.data["Energy"].iters, log1.data["Energy"].Mean.real, yerr=log1.data["Energy"].Sigma,label=log_name1)
    plt.errorbar(log2.data["Energy"].iters, log2.data["Energy"].Mean.real, yerr=log2.data["Energy"].Sigma,label=log_name2)
    if Egs is not None:
        plt.axhline(y=Egs, xmin=0, xmax=log1.data["Energy"].iters[-1], linewidth=2, color="k", label="Exact GS")
        
    plt.xlabel("Iterations")
    plt.ylabel("Energy")
    plt.legend(frameon=False)
    plt.tight_layout()

def plot_logger_energy(log1, log_name1, log2, log_name2, log3, log_name3,  Egs=None, title=None):
    plt.figure()
    if title is not None:
        plt.title(title)

    plt.errorbar(log1.data["Energy"].iters, log1.data["Energy"].Mean.real, yerr=log1.data["Energy"].Sigma,label=log_name1)
    plt.errorbar(log2.data["Energy"].iters, log2.data["Energy"].Mean.real, yerr=log2.data["Energy"].Sigma,label=log_name2)
    plt.errorbar(log3.data["Energy"].iters, log3.data["Energy"].Mean.real, yerr=log3.data["Energy"].Sigma,label=log_name3)
    if Egs is not None:
        plt.axhline(y=Egs, xmin=0, xmax=log1.data["Energy"].iters[-1], linewidth=2, color="k", label="Exact GS")
        
    plt.xlabel("Iterations")
    plt.ylabel("Energy")
    plt.legend(frameon=False)
    plt.tight_layout()

def plot_logger_renyi(log, log_name):
    plt.figure()
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    ax = axs[0]
    ax.errorbar(log.data["energy"].iters, log.data["energy"].Mean.real, yerr=log.data["energy"].Sigma, label=log_name, color='blue')
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Energy")
    ax.legend(frameon=False)
    
    ax = axs[1]
    ax.errorbar(log.data["FreeEnergy(Beta)"].iters, log.data["FreeEnergy(Beta)"]["value"],label=log_name, color='black')
    ax.set_xlabel("Iterations")
    ax.set_ylabel("FreeEnergy(Beta)")
    ax.legend(frameon=False)
    
    ax = axs[2]
    ax.errorbar(log.data["FreeEnergy(Beta)"].iters, log.data["FreeEnergy(Beta)"]["value"],label=log_name, color='orange')
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Entropy")
    ax.legend(frameon=False)
    plt.tight_layout()