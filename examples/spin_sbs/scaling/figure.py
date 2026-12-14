"""Draw chain diagnostics from saved CPU runs; requires only Matplotlib."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent


def main():
    """Show individual validation seeds instead of averaging the slow mode away."""
    rows = [
        json.loads(line)
        for name in ("samplers", "flip")
        for line in (HERE / f"{name}.jsonl").read_text().splitlines()
    ]
    names = {
        "exchange": "Nearest exchange",
        "hamiltonian": "Hamiltonian",
        "weighted": "Weighted exchange",
        "weighted_flip": "Weighted + global flip",
    }
    with plt.rc_context(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.linewidth": 0.55,
            "ytick.left": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(
            1, 3, figsize=(8, 2.65), sharey=True, layout="constrained"
        )
        for ax, (key, title) in zip(
            axes,
            [
                ("move", "Changed proposals (%)"),
                ("energy_rhat", r"Energy $\hat R$"),
                ("staggered_rhat", r"Staggered spin $\hat R$"),
            ],
            strict=True,
        ):
            ax.set_title(title, loc="left", fontsize=9)
            if key != "move":
                ax.axvline(1, lw=0.6, c="#68747C", ls=":")
            for i, probe in enumerate(names):
                for train, dy, color in [
                    ("exchange", 0.11, "#176597"),
                    ("hamiltonian", -0.11, "#B54D22"),
                ]:
                    points = [
                        r[key] * (100 if key == "move" else 1)
                        for r in rows
                        if r["train"] == train and r["sampler"] == probe
                    ]
                    assert len(points) == 4
                    ax.scatter(
                        points,
                        [3 - i + dy] * 4,
                        s=13,
                        facecolors="none",
                        edgecolors=color,
                        linewidths=0.85,
                        label=train.title() + " fit" if i == 0 else None,
                    )
            ax.set_yticks(range(4), list(names.values())[::-1])
            ax.set_ylim(-0.45, 3.45)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="outside lower center",
            ncols=2,
            frameon=False,
        )
        fig.savefig(
            HERE / "mixing.pdf", bbox_inches="tight", metadata={"CreationDate": None}
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
