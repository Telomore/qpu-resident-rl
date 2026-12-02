"""Plot reviewed many-qubit simulation evidence with exact reference curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qpu_rl.large_reference import expected_metrics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "docs/large-summary.json"
FALLBACK_REPORT = ROOT / "results/large_scaling/report.json"
DEFAULT_OUTPUT = ROOT / "assets/large_scaling.png"


def _input_path(path: Path | None) -> Path:
    """Resolve the reviewed summary or the raw report used to create it."""
    if path is not None:
        return path
    if DEFAULT_SUMMARY.exists():
        return DEFAULT_SUMMARY
    return FALLBACK_REPORT


def _load_conditions(path: Path) -> list[dict[str, Any]]:
    """Read condition rows from either the summary or the run report."""
    if not path.exists():
        raise FileNotFoundError(f"Evidence input does not exist: {path}")
    data = json.loads(path.read_text())
    rows = data.get("conditions", data.get("results", []))
    if not isinstance(rows, list):
        raise ValueError("Evidence input must contain a conditions list")
    return rows


def _condition_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Return fields needed for plotting across full and compact row formats."""
    case = row.get("case", row.get("config", row))
    result = row.get("result", row)
    summary = result.get("summary", row.get("summary", {}))
    resources = result.get("resources", row.get("resources", {}))
    result_config = result.get("config", {})
    system_qubits = case.get("n", case.get("system_qubits"))
    episodes = case.get("episodes")
    if system_qubits is None or episodes is None:
        return {}
    series = case.get("series", "scale" if system_qubits != 8 else "learning")
    return {
        "series": series,
        "system_qubits": int(system_qubits),
        "episodes": int(episodes),
        "policy_bits": int(
            case.get(
                "policy_bits",
                result_config.get("policy_bits", 1 if series == "compact_scale" else 2),
            )
        ),
        "good_actions": case.get("good_actions", result_config.get("good_actions")),
        "status": row.get("status", "completed" if summary else "unknown"),
        "summary": summary,
        "resources": resources,
        "shots": row.get("shots", summary.get("shots")),
        "phase_flip": bool(case.get("phase", case.get("phase_flip", False))),
        "learning_enabled": not bool(
            case.get("freeze", case.get("learning_enabled") is False)
        ),
        "invert_reward": bool(case.get("invert", case.get("invert_reward", False))),
    }


def _wilson_interval(successes: int, shots: int) -> tuple[float, float]:
    """Return a 95 percent Wilson interval for a binary outcome."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(0.975)
    frequency = successes / shots
    denominator = 1 + z**2 / shots
    center = (frequency + z**2 / (2 * shots)) / denominator
    half_width = (
        z
        * (frequency * (1 - frequency) / shots + z**2 / (4 * shots**2)) ** 0.5
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _expected_fidelity(fields: dict[str, Any]) -> float:
    """Recompute the independent exact fidelity for a condition."""
    from fractions import Fraction

    metrics = expected_metrics(
        fields["system_qubits"],
        fields["episodes"],
        good_actions=fields["good_actions"],
        learning_enabled=fields["learning_enabled"],
        invert_reward=fields["invert_reward"],
        policy_bits=fields["policy_bits"],
    )
    if fields["phase_flip"]:
        return float(
            Fraction(1, 4) * (1 - Fraction(metrics["all_edges_correct_probability"]))
        )
    return float(Fraction(metrics["global_fidelity"]))


def _observed(fields: dict[str, Any]) -> tuple[float, float, float] | None:
    """Return sampled fidelity and Wilson bounds for completed conditions."""
    if fields["status"] != "completed":
        return None
    summary = fields["summary"]
    value = summary.get("observed_ghz_fidelity")
    interval = summary.get("fidelity_wilson_95_percent_interval")
    shots = fields["shots"] or summary.get("shots")
    successes = summary.get("global_target_projection_successes")
    if value is None or shots is None:
        return None
    if interval is None and successes is not None:
        interval = _wilson_interval(int(successes), int(shots))
    if interval is None:
        return None
    return float(value), float(interval[0]), float(interval[1])


def make_scaling_figure(
    input_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Create the 8-qubit learning and system-size evidence figure.

    Expected values come from large_reference.expected_metrics. Observed values
    and Wilson intervals come only from completed simulator conditions. Resource
    labels report compiled circuit width and active qubits. A third panel compares
    controller width bounds with a 156-qubit Heron target snapshot.
    """
    evidence_path = _input_path(input_path)
    rows = [_condition_fields(row) for row in _load_conditions(evidence_path)]
    rows = [row for row in rows if row]
    destination = output_path or DEFAULT_OUTPUT
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 3, figsize=(18.5, 6.2))
    learning_ax, scaling_ax, capacity_ax = axes
    learning_episodes = [0, 1, 2, 4, 8, 16]
    learning_exact = [
        _expected_fidelity(
            {
                "system_qubits": 8,
                "episodes": episodes,
                "policy_bits": 2,
                "good_actions": None,
                "learning_enabled": True,
                "invert_reward": False,
                "phase_flip": False,
            }
        )
        for episodes in learning_episodes
    ]
    learning_ax.plot(
        learning_episodes,
        learning_exact,
        color="#176b87",
        marker="o",
        label="Independent exact expectation",
    )
    learning_rows = [
        row
        for row in rows
        if row["series"] == "learning"
        and row["system_qubits"] == 8
        and row["policy_bits"] == 2
    ]
    _plot_observed(learning_ax, learning_rows, "Observed MPS simulation")
    learning_ax.axhline(0.25, linestyle=":", color="0.45", linewidth=1)
    learning_ax.set(
        xlabel="Local Bell probes per edge, K",
        ylabel="Global GHZ fidelity",
        title="Learning at N = 8 system qubits",
        xlim=(-0.5, 16.8),
        ylim=(0, 1.04),
        xticks=learning_episodes,
    )
    learning_ax.grid(alpha=0.22)
    learning_ax.legend(loc="lower right", fontsize=8)

    scale_qubits = [8, 16, 32, 64]
    scale_exact = [
        _expected_fidelity(
            {
                "system_qubits": system_qubits,
                "episodes": 8,
                "policy_bits": 2,
                "good_actions": None,
                "learning_enabled": True,
                "invert_reward": False,
                "phase_flip": False,
            }
        )
        for system_qubits in scale_qubits
    ]
    scaling_ax.plot(
        scale_qubits,
        scale_exact,
        color="#176b87",
        marker="o",
        label="Independent exact expectation, K = 8",
    )
    scale_rows = [
        row
        for row in rows
        if row["episodes"] == 8
        and row["system_qubits"] in scale_qubits
        and row["policy_bits"] == 2
        and (
            row["series"] == "scale"
            or (row["series"] == "learning" and row["system_qubits"] == 8)
        )
    ]
    _plot_observed(scaling_ax, scale_rows, "2-bit confidence sample, 95% Wilson CI")
    _annotate_resources(scaling_ax, scale_rows)

    compact_reference = {
        "system_qubits": 64,
        "episodes": 8,
        "policy_bits": 1,
        "good_actions": None,
        "learning_enabled": True,
        "invert_reward": False,
        "phase_flip": False,
    }
    scaling_ax.plot(
        [64.65],
        [_expected_fidelity(compact_reference)],
        marker="D",
        markersize=8,
        markerfacecolor="none",
        color="#7a5195",
        linestyle="none",
        label="1-bit fail-switch exact reference",
    )
    compact_rows = [
        row
        for row in rows
        if row["series"] == "compact_scale"
        and row["policy_bits"] == 1
        and row["system_qubits"] == 64
        and row["episodes"] == 8
    ]
    compact_baseline_rows = [
        row
        for row in rows
        if row["series"] == "compact_baseline"
        and row["policy_bits"] == 1
        and row["system_qubits"] == 64
        and row["episodes"] == 0
    ]
    baseline_reference = {
        "system_qubits": 64,
        "episodes": 0,
        "policy_bits": 1,
        "good_actions": None,
        "learning_enabled": False,
        "invert_reward": False,
        "phase_flip": False,
    }
    scaling_ax.plot(
        [63.35],
        [_expected_fidelity(baseline_reference)],
        marker="D",
        markersize=8,
        markerfacecolor="none",
        color="#7a5195",
        linestyle="none",
        label="_nolegend_",
    )
    compact_rows = [{**row, "plot_x_offset": 0.65} for row in compact_rows]
    compact_baseline_rows = [
        {**row, "plot_x_offset": -0.65} for row in compact_baseline_rows
    ]
    _plot_observed(
        scaling_ax,
        compact_baseline_rows + compact_rows,
        "1-bit fail-switch sample, 95% Wilson CI",
        color="#7a5195",
        marker="^",
    )
    _annotate_resources(scaling_ax, compact_baseline_rows + compact_rows, policy_bits=1)
    scaling_ax.set(
        xlabel="Number of system qubits, N (compact N=64 markers slightly offset)",
        ylabel="Global GHZ fidelity",
        title="Scaling at K = 8 local probes per edge",
        xlim=(5, 68),
        ylim=(0, 1.14),
        xticks=scale_qubits,
    )
    scaling_ax.grid(alpha=0.22)
    scaling_ax.legend(loc="lower left", fontsize=8)

    target_capacity = 156
    capacity_values = [2 * 78, 3 * 51 + 1]
    capacity_labels = ["1-bit fail-switch\nN = 78", "2-bit confidence\nN = 51"]
    capacity_colors = ["#7a5195", "#176b87"]
    bars = capacity_ax.barh(
        [0, 1],
        capacity_values,
        color=capacity_colors,
        height=0.52,
    )
    capacity_ax.axvline(
        target_capacity,
        linestyle="--",
        color="#d45d00",
        linewidth=1.5,
    )
    capacity_ax.text(
        target_capacity - 1,
        0.5,
        "156-qubit width budget",
        ha="right",
        va="center",
        fontsize=8,
        color="#d45d00",
    )
    for bar, width in zip(bars, capacity_values, strict=True):
        capacity_ax.text(
            width - 2,
            bar.get_y() + bar.get_height() / 2,
            f"W = {width}",
            va="center",
            ha="right",
            color="white",
            fontweight="bold",
            fontsize=9,
        )
    capacity_ax.set(
        xlabel="Required circuit width (qubits)",
        title="Width budget on a 156-qubit Heron snapshot",
        xlim=(0, 180),
        yticks=[0, 1],
        yticklabels=capacity_labels,
    )
    capacity_ax.invert_yaxis()
    capacity_ax.grid(axis="x", alpha=0.22)
    figure.suptitle("Local entangler calibration followed by global GHZ evaluation")
    confidence64 = next(
        (
            row
            for row in scale_rows
            if row["system_qubits"] == 64
            and row["episodes"] == 8
            and _observed(row) is not None
        ),
        None,
    )
    pilot_shots = confidence64["shots"] if confidence64 else None
    if pilot_shots is None:
        pilot_note = "No completed 2-bit N=64 sample is present in the input."
    else:
        pilot_note = (
            f"The 2-bit N=64 K=8 retry uses {pilot_shots} shots; treat it as a "
            "sparse pilot and read its Wilson interval."
        )
    figure.text(
        0.5,
        0.071,
        "2-bit confidence: memory 2(N−1), width 3N+1. 1-bit fail-switch: "
        "memory N−1, width 2N; these are different controllers and update rules.",
        ha="center",
        fontsize=8,
    )
    figure.text(
        0.5,
        0.042,
        f"{pilot_note} Structured low-entanglement MPS is not arbitrary "
        "many-body scaling or quantum advantage. At N=64, widths are 193 and "
        "128; FakeTorino has 133.",
        ha="center",
        fontsize=8,
    )
    figure.text(
        0.5,
        0.017,
        "FakeKingston is an offline snapshot; access is unverified. Width bounds "
        "do not prove compilation, execution time, or device access.",
        ha="center",
        fontsize=8,
        color="#4a4a4a",
    )
    figure.tight_layout(rect=(0, 0.12, 1, 0.94))
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def _plot_observed(
    ax: Any,
    rows: list[dict[str, Any]],
    label: str,
    *,
    color: str = "#d45d00",
    marker: str = "s",
) -> None:
    """Plot observed points and their Wilson intervals for completed runs."""
    plotted_label = label
    for row in sorted(rows, key=lambda item: (item["system_qubits"], item["episodes"])):
        observed = _observed(row)
        if observed is None:
            continue
        value, lower, upper = observed
        x = (
            row["episodes"]
            if row["system_qubits"] == 8
            else row["system_qubits"] + row.get("plot_x_offset", 0.0)
        )
        ax.errorbar(
            x,
            value,
            yerr=[[value - lower], [upper - value]],
            fmt=marker,
            color=color,
            capsize=3,
            markersize=5,
            label=plotted_label,
        )
        plotted_label = "_nolegend_"


def _annotate_resources(
    ax: Any, rows: list[dict[str, Any]], *, policy_bits: int = 2
) -> None:
    """Label completed size points with total width and active qubit counts."""
    for row in rows:
        if _observed(row) is None:
            continue
        resources = row["resources"]
        default_width = (
            2 * row["system_qubits"]
            if policy_bits == 1
            else 3 * row["system_qubits"] + 1
        )
        width = resources.get("width", default_width)
        active = resources.get("active_qubits", "?")
        x = row["system_qubits"] + row.get("plot_x_offset", 0.0)
        label = (
            f"1b K{row['episodes']} W{width}/A{active}"
            if policy_bits == 1
            else f"2b W{width}/A{active}"
        )
        ax.annotate(
            label,
            (x, _observed(row)[0]),
            xytext=(4, -13),
            textcoords="offset points",
            fontsize=7,
            color="#4a4a4a",
        )


def main() -> None:
    """Parse command-line paths and save the scaling figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Summary or report JSON path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(make_scaling_figure(args.input, args.output))


if __name__ == "__main__":
    main()
