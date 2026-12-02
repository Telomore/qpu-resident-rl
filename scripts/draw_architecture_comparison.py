"""Draw the structural GPU/VRAM versus resident-QPU comparison."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Export an explanatory architecture diagram with no performance claims."""
    figure, axes = plt.subplots(figsize=(12, 8))
    figure.patch.set_facecolor("white")
    axes.set(xlim=(0, 1), ylim=(0, 1))
    axes.axis("off")
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.98)
    ink, blue, purple = "#163047", "#176d89", "#745096"

    def box(x, y, width, height, text, fill, fontsize=14):
        axes.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.01,rounding_size=0.015",
                facecolor=fill,
                edgecolor="none",
            )
        )
        axes.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            color=ink,
            fontsize=fontsize,
            linespacing=1.4,
        )

    def arrow(start, end, color=blue):
        axes.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=18,
                color=color,
                linewidth=1.7,
                shrinkA=6,
                shrinkB=6,
            )
        )

    axes.text(
        0.5,
        0.975,
        "Same location goal; different computing hardware",
        ha="center",
        fontsize=21,
        fontweight="bold",
        color=ink,
    )
    box(0.23, 0.82, 0.54, 0.08, "Python host: configure, build, and launch", "#f0f2f4")
    for x, color, fill, title, memory, operation in [
        (
            0.025,
            blue,
            "#edf6f9",
            "Classical GPU + VRAM",
            "VRAM arrays\nState, model, learning work",
            "GPU program\nAction → physics → reward\nUpdate learned model",
        ),
        (
            0.525,
            purple,
            "#f4eff8",
            "QPU circuit design",
            "Qubit registers\nState, Q values, shared work",
            "Circuit gates\nAction → finite physics → reward\nUpdate selected Q value",
        ),
    ]:
        axes.add_patch(
            FancyBboxPatch(
                (x, 0.29),
                0.45,
                0.46,
                boxstyle="round,pad=0.01,rounding_size=0.015",
                facecolor=fill,
                edgecolor=color,
                linewidth=1.2,
            )
        )
        axes.text(
            x + 0.225,
            0.705,
            title,
            ha="center",
            fontsize=17,
            color=color,
            fontweight="bold",
        )
        box(x + 0.04, 0.565, 0.34, 0.09, memory, "white")
        box(x + 0.04, 0.355, 0.34, 0.13, operation, "white", fontsize=13)
        arrow((x + 0.21, 0.565), (x + 0.21, 0.485), color)
        axes.plot(
            [x + 0.385, x + 0.415, x + 0.415, x + 0.385],
            [0.39, 0.39, 0.61, 0.61],
            color=color,
            linewidth=1.7,
        )
        arrow((x + 0.415, 0.61), (x + 0.38, 0.61), color)
        axes.text(
            x + 0.395,
            0.51,
            "Repeat",
            ha="center",
            fontsize=12,
            rotation=90,
            color=color,
        )
        arrow((0.5, 0.82), (x + 0.225, 0.76), color)
        arrow((x + 0.225, 0.285), (0.5, 0.22), color)
    box(0.23, 0.13, 0.54, 0.08, "Python host: collect final results", "#f0f2f4")
    axes.text(
        0.5,
        0.07,
        "Current implementation: Qiskit circuits simulated on a CPU",
        ha="center",
        fontsize=14,
        color=ink,
    )
    axes.text(
        0.5,
        0.025,
        "The GPU side is a structural comparison, not a measured baseline.",
        ha="center",
        fontsize=12,
        color=ink,
    )
    figure.savefig(
        ROOT / "assets/gpu_quantum_comparison.png", dpi=170, bbox_inches="tight"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
