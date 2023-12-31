import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

dpi = 300
plt.rcParams.update(
    {
        "savefig.dpi": dpi,
        "figure.dpi": dpi,
        "font.size": 9,
        "axes.labelsize": 9,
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
        "legend.borderpad": 0.2,
        "legend.handlelength": 1.2,
        "text.usetex": True,
        "font.family": "serif",
        "lines.markersize": 3,
    }
)

width_inches_single = 246.0 / 72.27
width_pixels_single = width_inches_single * dpi
height_pixels_single = width_pixels_single * (6.18 / 10)
FIG_SIZE_11 = (width_pixels_single / dpi, height_pixels_single / dpi)

# Define the system size and related variables
N = 16  # Size of the system
L = 4  # Lattice size, since N = L * L

# Data from the table provided
ansatz_data = {
    "RBMDO": {"alpha=beta": [1, 2, 3, 4], "FreeEnergy": [-20.433, -20.428, -20.437, -20.432]},
    # "DiagSBDO": {"ns": [4, 8, 16], "FreeEnergy": [-20.214, -20.354, -20.429]},
    "PEPDO": {"D": [2, 3], "FreeEnergy": [-20.420, -20.541]},
    # "LinesSBDO": {"D": [4, 8, 12, 16], "FreeEnergy": [-20.279, -20.284, -20.277, -20.276]},
    # 'MPDO': {'D': [4, 8, 16, 32], 'FreeEnergy': [-20.119, -20.405, -20.715, -20.813]},
    "MPDO": {"D": [4, 8, 16, 24], "FreeEnergy": [-20.119, -20.405, -20.715, -20.745]},
    "SnakeSBDO(n_s=2)": {"D": [4, 8, 12, 16], "FreeEnergy": [-20.346, -20.420, -20.468, -20.510]},
    # 'SnakeSBDO(n_s=4)': {'D': [4, 8, 12, 16], 'FreeEnergy': [-20.672, -20.765, -20.795, -20.799]},
    "SnakeSBDO(n_s=4)": {"D": [4, 8, 12], "FreeEnergy": [-20.672, -20.765, -20.795]},
}

# Define a single dictionary to map ansatz names to their plot configurations
plot_config = {
    "RBMDO": {"latex_label": "RBMDO", "annotation_offset": ("above", 5), "color_scheme": cm.Blues, "color_intensity": 0.8, "marker": "o"},
    "PEPDO": {"latex_label": "PEPDO", "annotation_offset": ("below", -5), "color_scheme": cm.Greens, "color_intensity": 0.8, "marker": "v"},
    "MPDO": {"latex_label": "MPDO", "annotation_offset": ("above", 5), "color_scheme": cm.Reds, "color_intensity": 0.8, "marker": "^"},
    "SnakeSBDO(n_s=2)": {
        "latex_label": "SnakeSBDO($n_s=2$)",
        "annotation_offset": ("below", -5),
        "color_scheme": cm.Purples,
        "color_intensity": 0.7,
        "marker": "s",
    },
    "SnakeSBDO(n_s=4)": {
        "latex_label": "SnakeSBDO($n_s=4$)",
        "annotation_offset": ("below", -5),
        "color_scheme": cm.Purples,
        "color_intensity": 0.9,
        "marker": "D",
    },
}

# DataFrame to hold all the data for plotting
plot_df = pd.DataFrame(columns=["Ansatz", "Num_Real_Parameters", "FreeEnergyDensity"])

# Markers for plotting
markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

# Populate the DataFrame and calculate the real parameters
for idx, (ansatz, data) in enumerate(ansatz_data.items()):
    for param, free_energy in zip(data[next(iter(data))], data["FreeEnergy"]):
        if ansatz == "RBMDO":
            num_params = 4 * param * (N**2)  # 2 * (alpha + beta) * N**2, and since alpha=beta, it's 4 * alpha * N
        elif ansatz == "DiagSBDO":
            num_params = 4 * param * N  # 2 * ns * N * 2
        elif ansatz == "PEPDO":
            num_params = 2 * ((L - 1) ** 2 * (param**4) + 4 * (L - 1) * (param**3) + 4 * param**2)
        elif ansatz == "LinesSBDO":
            num_params = 4 * L * ((L - 2) * param**2 + 2 * param)
        elif ansatz == "MPDO":
            num_params = (N - 2) * param**2 + 2 * param
        elif "SnakeSBDO" in ansatz:
            ns = int(ansatz.split("(")[1].split("=")[1].split(")")[0])
            num_params = ns * ((N - 2) * param**2 + 2 * param)

        plot_df = plot_df._append(
            {"Ansatz": ansatz, "Num_Real_Parameters": num_params, "FreeEnergyDensity": free_energy / N}, ignore_index=True  # Convert to density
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

    (line,) = ax.plot(x_values, y_values, label=label, marker=marker, linestyle="--", alpha=0.8, color=color_scheme(color_intensity))

    # Annotate the end of each line with the corresponding label
    x_label_pos = x_values.iloc[-1]
    y_label_pos = y_values.iloc[-1]
    direction, y_offset = config["annotation_offset"]
    ha_align = "right" if direction == "above" else "left"
    ha_align = "left" if ansatz == "RBMDO" else ha_align  # Adjust for RBMDO

    # Adjust position for DiagSBDO
    if ansatz == "DiagSBDO":
        x_label_pos += 2000  # Move to the right by increasing the x position
        y_label_pos += 0.003  # Move up by increasing the y position

    # Ensure the annotation is within the plot area
    # x_label_pos = max(min(x_label_pos, ax.get_xlim()[1] - 0.05 * ax.get_xlim()[1]), ax.get_xlim()[0] + 0.05 * ax.get_xlim()[1])
    # y_label_pos = max(min(y_label_pos, ax.get_ylim()[1] - 0.05 * ax.get_ylim()[1]), ax.get_ylim()[0] + 0.05 * ax.get_ylim()[1])

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()

    x_label_pos = max(min(x_label_pos, x_max), x_min)
    y_label_pos = max(min(y_label_pos, y_max), y_min)

    print(f"({x_min}, {x_max})")
    # print(f"({y_min}, {y_max})")
    print(f"({ansatz}: {x_label_pos}, {y_label_pos})")

    # if x_label_pos > 8000 - 3000:
    #     x_label_pos = 8000 - 2000

    if ansatz == "SnakeSBDO(n_s=2)":
        x_label_pos -= 2500
    elif ansatz == "SnakeSBDO(n_s=4)":
        x_label_pos -= 3500
    elif ansatz == "PEPDO":
        x_label_pos += 500

    # Adjust annotation position to be within the frame
    ax.annotate(
        label,
        xy=(x_label_pos, y_label_pos),
        xytext=(0, y_offset),  # Adjusted offset to position text
        textcoords="offset points",
        ha=ha_align,
        # va="center" if direction == "above" else "bottom",
        va="center",
        fontsize=8,
        color=line.get_color(),
        zorder=3,
        clip_on=True
    )

# Add the exact free energy reference line
line = ax.axhline(y=-20.91 / N, color="k", linestyle="-", label="Exact $F_{min}^{ED}$ / N")

# Annotate the line
ax.annotate(
    "Exact",
    xy=(2000, -20.91 / N),  # Position of the annotation point
    xytext=(0, 2),  # Offset of the text from the annotation point
    textcoords="offset points",
    ha="right",
    va="bottom",  # Alignment of the text
    fontsize=8,
    color=line.get_color(),
    zorder=3,
)

# Labeling and visual settings
ax.set_xlabel("Number of real parameters")
ax.set_ylabel(r"$F_R(\rho)/N$")
# ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.15), columnspacing=0.1)

fig.tight_layout()
fig.show()

# Save the figure to a file
fig.savefig("freeEnergy_density_vs_num_paras_IsingN16.pdf", bbox_inches="tight", dpi=300, pad_inches=0.02)
