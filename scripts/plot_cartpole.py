"""Plot archived resident CartPole simulator outcomes and circuit workflow."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "docs/cartpole-summary.json"
RAW_RESULTS = ROOT / "results/cartpole"
DEFAULT_LEARNING_OUTPUT = ROOT / "assets/cartpole_learning.png"
DEFAULT_WORKFLOW_OUTPUT = ROOT / "assets/cartpole_workflow.png"

INK = "#163047"
TEAL = "#167d91"
BLUE = "#277da1"
ORANGE = "#dc8a36"
PURPLE = "#7865a5"
PALE_BLUE = "#eef6f8"
PALE_PURPLE = "#f5f1f9"
HOST_FILL = "#f1f3f5"
GRID = "#d8e0e5"


def find_summary_input() -> Path | None:
    """Return the reviewed archive, or a raw CartPole result file if present."""
    if DEFAULT_SUMMARY.exists():
        return DEFAULT_SUMMARY
    candidates = sorted(RAW_RESULTS.glob("*.json")) if RAW_RESULTS.exists() else []
    return candidates[0] if candidates else None


def _read_rows(path: Path | None) -> list[dict[str, Any]]:
    """Load archived condition rows or one or more raw CLI result files."""
    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"CartPole evidence file does not exist: {path}")
        data = json.loads(path.read_text())
        rows = data.get("conditions", data.get("results"))
        if isinstance(rows, list):
            return [row for row in rows if isinstance(row, dict)]
        if "config" in data or "summary" in data:
            return [data]
        raise ValueError("CartPole evidence must contain conditions or a result.")

    if DEFAULT_SUMMARY.exists():
        return _read_rows(DEFAULT_SUMMARY)
    raw_paths = sorted(RAW_RESULTS.glob("*.json")) if RAW_RESULTS.exists() else []
    rows = []
    for raw_path in raw_paths:
        raw = json.loads(raw_path.read_text())
        if isinstance(raw, dict) and ("config" in raw or "summary" in raw):
            raw["_source_file"] = str(raw_path.relative_to(ROOT))
            rows.append(raw)
    return rows


def _as_float(value: Any) -> float | None:
    """Convert a JSON number or rational string to a finite float."""
    try:
        if isinstance(value, str) and "/" in value:
            result = float(Fraction(value))
        else:
            result = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return result if math.isfinite(result) else None


def _first_number(record: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    """Return the first available finite numeric field."""
    for key in keys:
        value = _as_float(record.get(key))
        if value is not None:
            return value
    return None


def _condition_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize planned archive rows and direct CLI result objects."""
    result = row.get("result", row)
    if not isinstance(result, dict):
        result = row
    case = row.get("case", row.get("config", result.get("config", {})))
    run_config = result.get("config", {}) if isinstance(result, dict) else {}
    if not isinstance(case, dict):
        case = {}
    if not isinstance(run_config, dict):
        run_config = {}
    summary = result.get("summary", row.get("summary", {}))
    if not isinstance(summary, dict):
        summary = {}

    status = row.get("status", result.get("status"))
    if status is None:
        status = "completed" if summary else "unknown"
    episodes = case.get("episodes", case.get("E", run_config.get("episodes")))
    horizon = case.get("horizon", run_config.get("horizon"))

    learning = case.get(
        "learning_enabled",
        run_config.get(
            "learning_enabled",
            not case.get(
                "freeze",
                case.get("freeze_learning", run_config.get("freeze_learning", False)),
            ),
        ),
    )
    mean = _first_number(
        summary,
        (
            "mean_evaluation_return",
            "mean_return",
            "observed_mean_return",
        ),
    )
    interval = None
    interval_kind = None
    for key, label in (
        (
            "mean_return_95_percent_hoeffding_interval",
            "pointwise 95% Hoeffding bound",
        ),
        (
            "mean_return_approximate_95_percent_interval",
            "pointwise approximate 95% interval",
        ),
        (
            "mean_return_95_percent_interval",
            "archived pointwise 95% interval",
        ),
    ):
        candidate = summary.get(key)
        if (
            isinstance(candidate, (list, tuple))
            and len(candidate) == 2
            and all(_as_float(value) is not None for value in candidate)
        ):
            interval = (_as_float(candidate[0]), _as_float(candidate[1]))
            interval_kind = label
            break
    if interval is None:
        low = _first_number(summary, ("mean_return_ci_low", "return_ci_low"))
        high = _first_number(summary, ("mean_return_ci_high", "return_ci_high"))
        if low is not None and high is not None:
            interval = (low, high)
            interval_kind = "archived pointwise 95% interval"

    reference = row.get("reference", result.get("reference", {}))
    if not isinstance(reference, dict):
        reference = {}
    reference_summary = reference.get("summary", reference)
    if not isinstance(reference_summary, dict):
        reference_summary = {}
    reference_mean = _first_number(
        reference_summary,
        (
            "mean_evaluation_return",
            "expected_mean_return",
            "exact_mean_return",
            "mean_return",
            "expected_return",
        ),
    )
    if reference_mean is None:
        return_summary = reference_summary.get("total_reward_per_episode", {})
        if isinstance(return_summary, dict):
            reference_mean = _as_float(return_summary.get("mean"))

    shots = row.get("shots", result.get("shots", summary.get("shots")))
    try:
        shots = int(shots) if shots is not None else None
    except (TypeError, ValueError):
        shots = None
    series = case.get("series", run_config.get("series"))
    simulator = result.get("simulator", row.get("simulator"))
    if isinstance(simulator, dict):
        simulator = " ".join(str(value) for value in simulator.values())
    return {
        "episodes": int(episodes) if episodes is not None else None,
        "horizon": int(horizon) if horizon is not None else None,
        "learning_enabled": bool(learning),
        "status": str(status),
        "mean": mean,
        "interval": interval,
        "interval_kind": interval_kind,
        "reference_mean": reference_mean,
        "shots": shots,
        "series": str(series).lower() if series is not None else "",
        "simulator": str(simulator).lower() if simulator is not None else "",
        "primary_curve": bool(
            case.get("primary_curve", row.get("primary_curve", False))
        ),
        "source": row.get("_source_file", "reviewed condition archive"),
    }


def load_cartpole_conditions(path: Path | None = None) -> list[dict[str, Any]]:
    """Return normalized condition records from the archive or raw reports."""
    return [_condition_fields(row) for row in _read_rows(path)]


def _completed_rows(
    path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return completed primary rows and explicit rows with missing outcomes."""
    normalized = load_cartpole_conditions(path)
    primary_series = {
        "learning",
        "training",
        "trained",
        "primary",
        "primary_learning",
        "frozen",
        "frozen_control",
        "frozen-control",
    }
    primary = [
        row
        for row in normalized
        if row["horizon"] == 6
        and (
            row["series"] in primary_series
            or row["primary_curve"]
            or (not row["learning_enabled"] and row["episodes"] == 32)
        )
        and not any(
            marker in row["simulator"]
            for marker in ("aer", "mps", "noise", "noisy", "statevector")
        )
    ]
    usable_statuses = {"completed", "complete", "success", "succeeded"}
    completed = []
    missing = []
    for row in primary:
        if (
            row["status"].lower() in usable_statuses
            and row["episodes"] is not None
            and row["horizon"] is not None
            and row["mean"] is not None
        ):
            completed.append(row)
        else:
            reason = row["status"]
            if reason.lower() in usable_statuses:
                reason = "missing mean or episode settings"
            missing.append({**row, "missing_reason": reason})
    return completed, missing


def load_primary_cartpole_conditions(
    path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return completed primary H=6 basis rows and omitted condition rows."""
    return _completed_rows(path)


def _horizon_colors(horizons: list[int]) -> dict[int, str]:
    """Assign stable, readable colors to each scheduled horizon."""
    palette = plt.get_cmap("tab10")
    return {horizon: palette(index % 10) for index, horizon in enumerate(horizons)}


def _add_legend(axes: Axes, horizons: list[int], colors: dict[int, str]) -> None:
    """Show horizon colors and marker meanings without hiding data points."""
    horizon_handles = [
        Line2D(
            [0],
            [0],
            color=colors[horizon],
            marker="o",
            linewidth=1.4,
            label=f"H = {horizon}",
        )
        for horizon in horizons
    ]
    style_handles = [
        Line2D(
            [0],
            [0],
            color=INK,
            marker="o",
            linestyle="none",
            label="Learning enabled",
        ),
        Line2D(
            [0],
            [0],
            color=INK,
            marker="s",
            linestyle="none",
            label="Frozen Q control",
        ),
        Line2D(
            [0],
            [0],
            color=INK,
            marker="D",
            markerfacecolor="none",
            linestyle="none",
            label="Independent reference, if archived",
        ),
    ]
    if horizon_handles:
        legend = axes.legend(
            handles=horizon_handles,
            title="Horizon color",
            loc="best",
            frameon=False,
            fontsize=8,
        )
        axes.add_artist(legend)
    axes.legend(
        handles=style_handles,
        loc="upper left",
        frameon=False,
        fontsize=8,
    )


def make_learning_figure(
    input_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Plot completed mean returns against episodes with archived intervals.

    Each marker is an archived condition. Error bars use the pointwise interval
    already stored with that condition. The chart does not pool, smooth, or
    interpolate observations. Incomplete runs do not receive a plotted value.
    """
    rows, missing_rows = _completed_rows(input_path)
    destination = output_path or DEFAULT_LEARNING_OUTPUT
    destination.parent.mkdir(parents=True, exist_ok=True)
    horizons = sorted({row["horizon"] for row in rows})
    colors = _horizon_colors(horizons)

    figure, axes_array = plt.subplots(1, 2, figsize=(13.4, 5.8), sharey=True)
    trained_axis, frozen_axis = axes_array
    figure.patch.set_facecolor("white")
    figure.suptitle(
        "Resident CartPole-like learning: primary H = 6 held-out returns",
        fontsize=17,
        fontweight="bold",
        color=INK,
        y=0.98,
    )
    for axis, enabled, marker, title in (
        (trained_axis, True, "o", "Learning enabled"),
        (frozen_axis, False, "s", "Frozen Q-table control"),
    ):
        selected = [
            row
            for row in rows
            if row["learning_enabled"] is enabled and row["mean"] is not None
        ]
        axis.set_title(title, color=INK, fontsize=12, pad=12)
        axis.set_xlabel("Training episodes, E")
        axis.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.75)
        axis.set_axisbelow(True)
        if not selected:
            if rows:
                axis.text(
                    0.5,
                    0.5,
                    "No completed condition with a reported mean",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    color="#667786",
                    fontsize=9,
                    wrap=True,
                )
            continue

        for row in selected:
            horizon = row["horizon"]
            mean = row["mean"]
            color = colors[horizon]
            interval = row["interval"]
            yerr = None
            if interval is not None and interval[0] <= mean <= interval[1]:
                low, high = interval
                yerr = [[max(0.0, mean - low)], [max(0.0, high - mean)]]
            axis.errorbar(
                row["episodes"],
                mean,
                yerr=yerr,
                marker=marker,
                markersize=7,
                capsize=3,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
                linewidth=1.2,
                alpha=0.9,
            )
            if row["reference_mean"] is not None:
                axis.plot(
                    row["episodes"],
                    row["reference_mean"],
                    marker="D",
                    markersize=6,
                    markerfacecolor="none",
                    markeredgecolor=color,
                    linestyle="none",
                )

    trained_axis.set_ylabel("Evaluation return (macro-steps)")
    if rows:
        max_horizon = max(row["horizon"] for row in rows)
        for axis in axes_array:
            axis.set_xlim(-1, 33)
            axis.set_ylim(0, max(1.0, max_horizon * 1.12))
            axis.set_xticks([0, 4, 8, 16, 32])
        _add_legend(trained_axis, horizons, colors)
        _add_legend(frozen_axis, horizons, colors)
    else:
        for axis in axes_array:
            axis.set_xlim(-1, 33)
            axis.set_ylim(0, 6.72)
            axis.set_xticks([0, 4, 8, 16, 32])
        figure.text(
            0.5,
            0.51,
            "Primary H = 6 basis-simulator conditions are pending archive.\n"
            "H = 1/2 pilots and Aer checks are excluded from this curve.",
            ha="center",
            va="center",
            color="#667786",
            fontsize=11,
        )

    interval_kinds = sorted(
        {row["interval_kind"] for row in rows if row["interval_kind"] is not None}
    )
    interval_note = (
        "; ".join(interval_kinds)
        if interval_kinds
        else "no archived pointwise intervals available"
    )
    footer = (
        "Points are archived simulator means; bars use the archived intervals. "
        "Only primary H = 6 basis-simulator conditions are shown. Aer pilots, "
        "H = 1/2 checks, and noisy runs are separate. Intervals are pointwise, "
        "not simultaneous. No smoothing or interpolation."
    )
    if missing_rows:
        status_list = ", ".join(
            f"E={row['episodes']} ({row['missing_reason']})" for row in missing_rows
        )
        footer += f" Missing conditions, no point shown: {status_list}."
    figure.text(
        0.5,
        0.06,
        f"{footer}\nInterval fields found: {interval_note}.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#526574",
    )
    figure.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.22, wspace=0.12)
    figure.savefig(
        destination,
        dpi=190,
        bbox_inches="tight",
        metadata={"Title": "Archived resident CartPole simulation returns"},
    )
    plt.close(figure)
    return destination


def _box(
    axes: Axes,
    x: float,
    y: float,
    text: str,
    *,
    width: float,
    height: float,
    fill: str = "white",
    edge: str = "none",
    text_color: str = INK,
    fontsize: float = 10.5,
) -> None:
    """Draw a rounded flow node with centered, short explanatory text."""
    axes.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.1 if edge != "none" else 0,
        )
    )
    axes.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        color=text_color,
        fontsize=fontsize,
        linespacing=1.25,
    )


def _arrow(
    axes: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = TEAL,
    connection: str = "arc3,rad=0",
) -> None:
    """Connect process nodes with a compact arrow."""
    axes.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            connectionstyle=connection,
            mutation_scale=13,
            linewidth=1.5,
            color=color,
            shrinkA=5,
            shrinkB=5,
        )
    )


def make_workflow_figure(output_path: Path | None = None) -> Path:
    """Draw the all-in-circuit training boundary and 156-qubit allocation."""
    destination = output_path or DEFAULT_WORKFLOW_OUTPUT
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(figsize=(14.5, 9.4))
    figure.patch.set_facecolor("white")
    axes.set(xlim=(0, 1), ylim=(0, 1))
    axes.axis("off")
    figure.subplots_adjust(left=0.025, right=0.975, top=0.97, bottom=0.03)
    axes.text(
        0.5,
        0.98,
        "Resident CartPole-like learning in one circuit",
        ha="center",
        va="top",
        fontsize=20,
        fontweight="bold",
        color=INK,
    )

    axes.text(
        0.045,
        0.90,
        "BEFORE SUBMISSION — PYTHON BUILDS A FIXED CIRCUIT",
        fontsize=11,
        color=INK,
    )
    host_boxes = (
        (0.045, "Declare finite physics\nand fixed episode schedule"),
        (0.365, "Compile state/action map;\nunroll training + evaluation"),
        (0.685, "Compile and submit\none circuit batch"),
    )
    for x, label in host_boxes:
        _box(
            axes,
            x,
            0.785,
            label,
            width=0.27,
            height=0.09,
            fill=HOST_FILL,
            fontsize=10,
        )
    _arrow(axes, (0.315, 0.83), (0.365, 0.83), color="#73818d")
    _arrow(axes, (0.635, 0.83), (0.685, 0.83), color="#73818d")

    axes.add_patch(
        FancyBboxPatch(
            (0.025, 0.335),
            0.95,
            0.405,
            boxstyle="round,pad=0.012,rounding_size=0.015",
            facecolor=PALE_BLUE,
            edgecolor=BLUE,
            linewidth=1.2,
        )
    )
    axes.text(
        0.05,
        0.715,
        "INSIDE THE 156-QUBIT CIRCUIT — ONE SHOT IS ONE INDEPENDENT LEARNER",
        fontsize=11,
        color=BLUE,
    )
    _arrow(axes, (0.82, 0.785), (0.82, 0.742), color="#73818d")

    train_nodes = (
        (0.045, "8-bit environment\nstate + persistent Q"),
        (0.285, "Read 4 coordinate MSBs;\nchoose one of 2 actions"),
        (0.525, "Physics gates apply force;\nupdate state and done"),
        (0.765, "Reward bit and Q update;\nkeep learned memory"),
    )
    for x, label in train_nodes:
        _box(axes, x, 0.535, label, width=0.19, height=0.10, fill="white", fontsize=9.5)
    for index in range(3):
        _arrow(axes, (0.235 + 0.24 * index, 0.585), (0.285 + 0.24 * index, 0.585))
    axes.plot([0.86, 0.86, 0.14], [0.65, 0.675, 0.675], color=TEAL, linewidth=1.4)
    _arrow(axes, (0.14, 0.675), (0.14, 0.635))
    axes.text(
        0.5,
        0.656,
        "Next fixed step: advance environment state; preserve Q table",
        ha="center",
        fontsize=9.3,
        color=TEAL,
    )
    axes.text(
        0.5,
        0.505,
        "Reward is a survival bit computed by physics gates; it is not "
        "a Bell-probe reward.",
        ha="center",
        fontsize=9.2,
        color=PURPLE,
    )

    axes.text(0.06, 0.455, "AFTER THE FIXED TRAINING SCHEDULE", fontsize=10, color=INK)
    eval_nodes = (
        (0.08, "Reset environment only;\nretain learned Q"),
        (0.385, "Greedy actions and physics;\nlearning disabled"),
        (0.69, "Passively log steps;\nmeasure Q at the end"),
    )
    for x, label in eval_nodes:
        _box(
            axes,
            x,
            0.365,
            label,
            width=0.23,
            height=0.07,
            fill=PALE_PURPLE,
            fontsize=9.3,
        )
    _arrow(axes, (0.31, 0.4), (0.385, 0.4))
    _arrow(axes, (0.615, 0.4), (0.69, 0.4))

    _box(
        axes,
        0.13,
        0.23,
        "AFTER EXECUTION: analyze final counts and compare\n"
        "with the independent reference.\n"
        "No reward or trajectory is sent back to control training.",
        width=0.74,
        height=0.065,
        fill=HOST_FILL,
        fontsize=9.7,
    )
    _arrow(axes, (0.805, 0.335), (0.805, 0.298), color="#73818d")

    axes.text(
        0.05,
        0.167,
        "Logical width allocation: 156 qubits",
        fontsize=10.2,
        fontweight="bold",
        color=INK,
    )
    segments = (
        (96, "Q memory · 96", TEAL),
        (16, "Environment · 16", BLUE),
        (4, "Flags · 4", ORANGE),
        (40, "Shared work · 40", PURPLE),
    )
    left = 0.05
    total_width = 0.90
    for size, label, color in segments:
        width = total_width * size / 156
        axes.add_patch(
            FancyBboxPatch(
                (left, 0.098),
                width,
                0.042,
                boxstyle="round,pad=0.001,rounding_size=0.004",
                facecolor=color,
                edgecolor="white",
                linewidth=0.7,
            )
        )
        if size >= 16:
            axes.text(
                left + width / 2,
                0.119,
                label,
                ha="center",
                va="center",
                fontsize=8.5 if size == 16 else 9,
                color="white",
                fontweight="bold",
            )
        left += width
    axes.text(
        0.5,
        0.065,
        "Flags = current/next done + action + reward. Environment = current/next "
        "8-bit state.\n"
        "Four observation bits are views of coordinate MSBs; state aliasing is "
        "approximate.",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#526574",
    )
    axes.text(
        0.5,
        0.018,
        "Coarse finite-grid task — not CartPole-v1 solved. No real QPU job or "
        "quantum-advantage claim.",
        ha="center",
        va="center",
        fontsize=8.5,
        color=INK,
    )
    figure.savefig(
        destination,
        dpi=190,
        bbox_inches="tight",
        metadata={"Title": "Resident CartPole circuit workflow and qubit allocation"},
    )
    plt.close(figure)
    return destination


def main() -> None:
    """Regenerate the CartPole evidence and workflow figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--learning-output", type=Path, default=DEFAULT_LEARNING_OUTPUT)
    parser.add_argument("--workflow-output", type=Path, default=DEFAULT_WORKFLOW_OUTPUT)
    args = parser.parse_args()
    learning = make_learning_figure(args.input, args.learning_output)
    workflow = make_workflow_figure(args.workflow_output)
    print(f"Wrote {learning} and {workflow}.")


if __name__ == "__main__":
    main()
