import matplotlib.cm as cm
import matplotlib.pyplot as plt
import pandas as pd

dpi = 300
fontsize = 8
plt.rcParams.update(
    {
        "savefig.dpi": dpi,
        "figure.dpi": dpi,
        "font.size": fontsize,
        "axes.labelsize": fontsize + 1,
        "xtick.labelsize": fontsize + 1,
        "ytick.labelsize": fontsize + 1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "ytick.minor.visible": True,
        # "xtick.minor.visible": True,
        # "xtick.top": True,
        # "ytick.right": True,
        "legend.fontsize": fontsize,
        "legend.title_fontsize": fontsize,
        "legend.borderpad": 0.2,
        "legend.handlelength": 1.2,
        "text.usetex": True,
        "font.family": "serif",
        "lines.markersize": 3,
        "axes.linewidth": 1.0,
    }
)

# width_inches_single = 246.0 / 72.27
# width_inches_single = 246.0 / 72.27 * 0.8
# width_pixels_single = width_inches_single * dpi
# height_pixels_single = width_pixels_single * (6.18 / 10)
# FIG_SIZE_11 = (width_pixels_single / dpi, height_pixels_single / dpi)

# convert points to inches
width_inches_single = 246.0 / 72.27
width_inches_double = 510 / 72.27
height_inches_single = width_inches_single * (6.18 / 10)

FIG_SIZE_11 = (width_inches_double / 3, width_inches_double / 3 * (4.25 / 5))

# Define the system size and related variables
N = 16  # Size of the system
L = 4  # Lattice size, since N = L * L

# Data from the table provided
ansatz_data = {
    "RBM": {
        "alpha=beta": [1, 2, 3, 4],
        "FreeEnergy": [-20.433, -20.428, -20.437, -20.432],
    },
    "EPS": {"w": [2], "FreeEnergy": [-20.381]},
    # "DiagSBS": {"ns": [4, 8, 16], "FreeEnergy": [-20.214, -20.354, -20.429]},
    "PEPS": {"D": [2, 3], "FreeEnergy": [-20.420, -20.541]},
    # "LinesSBS": {"D": [4, 8, 12, 16], "FreeEnergy": [-20.279, -20.284, -20.277, -20.276]},
    # 'MPS': {'D': [4, 8, 16, 32], 'FreeEnergy': [-20.119, -20.405, -20.715, -20.813]},
    "MPS": {"D": [4, 8, 16, 24], "FreeEnergy": [-20.119, -20.405, -20.715, -20.745]},
    "SnakeSBS(n_s=2)": {
        "D": [4, 8, 12, 16],
        "FreeEnergy": [-20.346, -20.420, -20.468, -20.510],
    },
    # 'SnakeSBS(n_s=4)': {'D': [4, 8, 12, 16], 'FreeEnergy': [-20.672, -20.765, -20.795, -20.799]},
    "SnakeSBS(n_s=4)": {"D": [4, 8, 12], "FreeEnergy": [-20.672, -20.765, -20.795]},
}

# Define a single dictionary to map ansatz names to their plot configurations
plot_config = {
    "RBM": {
        "latex_label": "RBM",
        "annotation_direction": "above",
        "color_scheme": cm.Blues,
        "color_intensity": 0.8,
        "marker": "o",
        "x_offset": 0,
        "y_offset": 5,
    },
    "EPS": {
        "latex_label": "EPS",
        "annotation_direction": "above",
        "color_scheme": cm.Oranges,
        "color_intensity": 0.8,
        "marker": "P",
        "x_offset": 500,
        "y_offset": 5,
    },
    "PEPS": {
        "latex_label": "PEPS",
        "annotation_direction": "below",
        "color_scheme": cm.Greens,
        "color_intensity": 0.8,
        "marker": "v",
        "x_offset": -1500,
        "y_offset": -5,
    },
    "MPS": {
        "latex_label": "MPS",
        "annotation_direction": "above",
        "color_scheme": cm.Reds,
        "color_intensity": 0.8,
        "marker": "^",
        "x_offset": 0,
        "y_offset": 5,
    },
    "SnakeSBS(n_s=2)": {
        "latex_label": "SnakeSBS($n_s$=2)",
        "annotation_direction": "below",
        "color_scheme": cm.Purples,
        "color_intensity": 0.7,
        "marker": "s",
        # "x_offset": -2700,
        "x_offset": -3200,
        "y_offset": -5,
    },
    "SnakeSBS(n_s=4)": {
        "latex_label": "SnakeSBS($n_s$=4)",
        "annotation_direction": "below",
        "color_scheme": cm.Purples,
        "color_intensity": 0.9,
        "marker": "D",
        # "x_offset": -3600,
        "x_offset": -4100,
        "y_offset": -5,
    },
}


# DataFrame to hold all the data for plotting
plot_df = pd.DataFrame(columns=["Ansatz", "Num_Real_Parameters", "FreeEnergyDensity"])

# Markers for plotting
markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

# Populate the DataFrame and calculate the real parameters
for _idx, (ansatz, data) in enumerate(ansatz_data.items()):
    for param, free_energy in zip(data[next(iter(data))], data["FreeEnergy"]):
        if ansatz == "RBM":
            num_params = (
                4 * param * (N**2)
            )  # 2 * (alpha + beta) * N**2, and since alpha=beta, it's 4 * alpha * N
        elif ansatz == "EPS":
            num_params = ((2 ** (param * param)) ** 2) * (L - 1) * (L - 1)
        elif ansatz == "DiagSBS":
            num_params = 4 * param * N  # 2 * ns * N * 2
        elif ansatz == "PEPS":
            num_params = 2 * (
                (L - 1) ** 2 * (param**4) + 4 * (L - 1) * (param**3) + 4 * param**2
            )
        elif ansatz == "LinesSBS":
            num_params = 4 * L * ((L - 2) * param**2 + 2 * param)
        elif ansatz == "MPS":
            num_params = (N - 2) * param**2 + 2 * param
        elif "SnakeSBS" in ansatz:
            ns = int(ansatz.split("(")[1].split("=")[1].split(")")[0])
            num_params = ns * ((N - 2) * param**2 + 2 * param)

        plot_df = plot_df._append(
            {
                "Ansatz": ansatz,
                "Num_Real_Parameters": num_params,
                "FreeEnergyDensity": free_energy / N,
            },
            ignore_index=True,  # Convert to density
        )

# Plotting
fig, ax = plt.subplots(figsize=FIG_SIZE_11)


# Plot each line and annotate it
for ansatz, config in plot_config.items():
    df_filtered = plot_df[plot_df["Ansatz"] == ansatz]
    x_values = df_filtered["Num_Real_Parameters"]
    y_values = df_filtered["FreeEnergyDensity"]
    label = config["latex_label"]
    color_scheme = config["color_scheme"]
    color_intensity = config["color_intensity"]
    marker = config["marker"]

    (line,) = ax.plot(
        x_values,
        y_values,
        label=label,
        marker=marker,
        linestyle="--",
        alpha=0.7,
        color=color_scheme(color_intensity),
    )

    # Annotate the end of each line with the corresponding label
    x_label_pos = x_values.iloc[-1]
    y_label_pos = y_values.iloc[-1]
    direction = config["annotation_direction"]
    ha_align = "right" if direction == "above" else "left"
    ha_align = "left" if ansatz == "RBM" else ha_align

    # Ensure the annotation is within the plot area
    # x_label_pos = max(min(x_label_pos, ax.get_xlim()[1] - 0.05 * ax.get_xlim()[1]), ax.get_xlim()[0] + 0.05 * ax.get_xlim()[1])
    # y_label_pos = max(min(y_label_pos, ax.get_ylim()[1] - 0.05 * ax.get_ylim()[1]), ax.get_ylim()[0] + 0.05 * ax.get_ylim()[1])

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    x_label_pos = max(min(x_label_pos, x_max), x_min)
    y_label_pos = max(min(y_label_pos, y_max), y_min)

    x_offset, y_offset = config["x_offset"], config["y_offset"]
    x_label_pos += x_offset
    # y_label_pos += y_offset

    # Adjust annotation position to be within the frame
    ax.annotate(
        label,
        xy=(x_label_pos, y_label_pos),
        xytext=(0, y_offset),  # Adjusted offset to position text
        textcoords="offset points",
        ha=ha_align,
        # va="center" if direction == "above" else "bottom",
        va="center",
        fontsize=7,
        color=line.get_color(),
        zorder=3,
        clip_on=True,
    )

# Add the exact free energy reference line
line = ax.axhline(
    y=-20.91 / N, color=cm.Greys(0.5), linestyle="-", label="Exact $F_{min}^{ED}$ / N"
)


# Annotate the line
ax.annotate(
    "Exact",
    xy=(2000, -20.91 / N),  # Position of the annotation point
    xytext=(0, 2),  # Offset of the text from the annotation point
    textcoords="offset points",
    ha="right",
    va="bottom",  # Alignment of the text
    fontsize=7,
    color=line.get_color(),
    zorder=3,
)

# use log-scale for the x-axis
# ax.set_xscale("log")

# Labeling and visual settings
ax.set_xlabel("Number of parameters", labelpad=0.1)
ax.set_ylabel(r"$F_R(\rho)/N$", labelpad=0.1)
# ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.15), columnspacing=0.1)

fig.tight_layout()
fig.show()

# Save the figure to a file
fig.savefig(
    "freeEnergy_density_vs_num_params_IsingN16.pdf",
    bbox_inches="tight",
    dpi=300,
    pad_inches=0.02,
)
