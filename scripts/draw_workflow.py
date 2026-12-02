"""Draw the resident learning workflow and synchronize its Mermaid overview."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
MERMAID_PATH = ROOT / "docs/diagrams/resident-workflow.mmd"

INK = "#163047"
BLUE = "#116b8a"
PURPLE = "#735096"
PALE_BLUE = "#edf6f9"
PALE_PURPLE = "#f3eef8"
HOST_FILL = "#f0f2f4"


def _box(
    axes: Axes,
    x: float,
    y: float,
    text: str,
    *,
    width: float = 0.27,
    height: float = 0.095,
    fill: str = "white",
    color: str = INK,
    font_size: float = 14,
) -> None:
    """Place a consistently sized process node in normalized figure space."""
    axes.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.012",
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
        fontsize=font_size,
        color=color,
        linespacing=1.45,
    )


def _arrow(axes: Axes, start: tuple[float, float], finish: tuple[float, float]) -> None:
    """Connect process nodes while leaving a small gap at each end."""
    axes.add_patch(
        FancyArrowPatch(
            start,
            finish,
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.7,
            color=BLUE,
            shrinkA=6,
            shrinkB=6,
        )
    )


def draw_workflow() -> None:
    """Export a labeled conceptual diagram, without invented experimental data."""
    figure, axes = plt.subplots(figsize=(12, 10.5))
    figure.patch.set_facecolor("white")
    axes.set(xlim=(0, 1), ylim=(0, 1))
    axes.axis("off")
    figure.subplots_adjust(left=0.025, right=0.975, bottom=0.02, top=0.98)

    axes.text(
        0.5,
        0.975,
        "How the resident learning circuit works",
        ha="center",
        va="top",
        fontsize=23,
        fontweight="bold",
        color=INK,
    )
    axes.text(0.04, 0.905, "1  PYTHON HOST: BEFORE EXECUTION", fontsize=13, color=INK)
    _box(axes, 0.045, 0.785, "Choose target\nand qubit budget", fill=HOST_FILL)
    _box(axes, 0.365, 0.785, "Build all training\nand evaluation gates", fill=HOST_FILL)
    _box(axes, 0.685, 0.785, "Compile and\nsubmit once", fill=HOST_FILL)
    _arrow(axes, (0.315, 0.8325), (0.365, 0.8325))
    _arrow(axes, (0.635, 0.8325), (0.685, 0.8325))

    axes.add_patch(
        FancyBboxPatch(
            (0.025, 0.295),
            0.95,
            0.435,
            boxstyle="round,pad=0.01,rounding_size=0.014",
            facecolor=PALE_BLUE,
            edgecolor=BLUE,
            linewidth=1.3,
        )
    )
    axes.text(
        0.05,
        0.695,
        "2  INSIDE THE CIRCUIT: ONE INDEPENDENT SHOT",
        fontsize=13,
        color=BLUE,
    )
    _arrow(axes, (0.82, 0.785), (0.82, 0.735))
    _box(axes, 0.055, 0.515, "Agent memory\nSelect gate action")
    _box(axes, 0.365, 0.515, "Environment\nBell probe on a pair")
    _box(
        axes,
        0.675,
        0.515,
        "Quantum reward\nUpdate edge memory",
        fill=PALE_PURPLE,
        color=PURPLE,
    )
    _arrow(axes, (0.325, 0.5625), (0.365, 0.5625))
    _arrow(axes, (0.635, 0.5625), (0.675, 0.5625))
    # The loop is an unrolled schedule, not host feedback or a runtime branch.
    axes.plot([0.81, 0.81, 0.19], [0.618, 0.655, 0.655], color=BLUE, lw=1.7)
    _arrow(axes, (0.19, 0.655), (0.19, 0.618))
    axes.text(
        0.5,
        0.63,
        "Next scheduled probe: reset probe/work; keep learned memory",
        ha="center",
        fontsize=12,
        color=BLUE,
    )
    axes.text(
        0.5,
        0.47,
        "After all fixed training rounds: evaluate with learning disabled",
        ha="center",
        fontsize=13,
        color=INK,
    )
    # Start evaluation at the system reset, not at the terminal verifier.
    axes.plot(
        [0.81, 0.81, 0.96, 0.96, 0.19],
        [0.515, 0.495, 0.495, 0.445, 0.445],
        color=BLUE,
        lw=1.7,
    )
    _arrow(axes, (0.19, 0.445), (0.19, 0.425))
    _box(axes, 0.055, 0.325, "Reset system only\nKeep learned policy")
    _box(axes, 0.365, 0.325, "Use learned actions\nto assemble GHZ")
    _box(axes, 0.675, 0.325, "Inverse GHZ check\nMeasure at the end")
    _arrow(axes, (0.325, 0.3725), (0.365, 0.3725))
    _arrow(axes, (0.635, 0.3725), (0.675, 0.3725))

    axes.text(0.04, 0.245, "3  PYTHON HOST: AFTER EXECUTION", fontsize=13, color=INK)
    _box(
        axes,
        0.055,
        0.13,
        "Read final counts and learned policy; compare with exact reference",
        width=0.89,
        height=0.075,
        fill=HOST_FILL,
        font_size=14,
    )
    _arrow(axes, (0.81, 0.295), (0.81, 0.205))
    axes.text(
        0.5,
        0.075,
        "156-qubit budget: 78 system + 77 memory + 1 reward (compact)",
        ha="center",
        fontsize=13,
        color=INK,
    )
    axes.text(
        0.5,
        0.04,
        "or 51 system + 100 memory + 3 work/reward = 154 (confidence)",
        ha="center",
        fontsize=13,
        color=INK,
    )
    axes.text(
        0.5,
        0.002,
        "Conceptual circuit workflow: simulated with Aer; no real QPU run",
        ha="center",
        fontsize=12,
        color=BLUE,
    )
    for extension in ("svg", "png"):
        destination = ROOT / f"assets/resident_workflow.{extension}"
        figure.savefig(
            destination,
            dpi=170,
            bbox_inches="tight",
            metadata={"Title": "Resident learning workflow"},
        )
        if extension == "svg":
            # Matplotlib adds trailing spaces to paths; keep reviewed diffs clean.
            destination.write_text(
                "\n".join(
                    line.rstrip() for line in destination.read_text().splitlines()
                )
                + "\n"
            )
    plt.close(figure)


def synchronize_mermaid() -> None:
    """Keep the Markdown overview equal to the standalone Mermaid source."""
    document_path = ROOT / "docs/workflow.md"
    source = MERMAID_PATH.read_text().rstrip()
    document = document_path.read_text()
    prefix, remaining = document.split("<!-- mermaid:start -->", 1)
    _, suffix = remaining.split("<!-- mermaid:end -->", 1)
    document_path.write_text(
        prefix
        + "<!-- mermaid:start -->\n\n```mermaid\n"
        + source
        + "\n```\n\n<!-- mermaid:end -->"
        + suffix
    )


def main() -> None:
    """Create reviewed visual assets and update their copyable source block."""
    draw_workflow()
    synchronize_mermaid()
    print("Wrote workflow SVG/PNG and synchronized the Mermaid overview.")


if __name__ == "__main__":
    main()
