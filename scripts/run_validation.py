"""Reproduce ideal learning, ablations, and bounded target/noise assessments."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qpu_rl.circuit import Experiment, build_circuit
from qpu_rl.execution import (
    NoiseSettings,
    execute_simulator,
    profile_ibm_target,
    summarize_counts,
    versions,
)
from qpu_rl.reference import expected_return, return_distribution, train_and_evaluate


def reference_data(config: Experiment) -> tuple[float, dict[str, float]]:
    """Serialize the independent exact final-Q/return distribution."""
    joint = train_and_evaluate(
        config.episodes,
        config.task,
        learning_enabled=config.learning_enabled,
        bootstrap_enabled=config.bootstrap_enabled,
    )
    probabilities = {
        f"{','.join(map(str, table))};{reward}": float(probability)
        for (table, reward), probability in return_distribution(joint).items()
    }
    return float(expected_return(joint)), probabilities


def evaluate(config: Experiment, shots: int, seed: int) -> dict:
    """Compare one sampled complete circuit against the independent reference."""
    result = execute_simulator(build_circuit(config), shots=shots, seed=seed)
    summary = summarize_counts(result.pop("counts"), config.task)
    exact_mean, expected = reference_data(config)
    observed = {key: count / shots for key, count in summary["joint_counts"].items()}
    total_variation = 0.5 * sum(
        abs(observed.get(key, 0) - expected.get(key, 0))
        for key in observed.keys() | expected.keys()
    )
    return {
        "config": asdict(config),
        "kind": "ideal simulation",
        "exact_mean_return": exact_mean,
        "joint_total_variation": total_variation,
        "summary": summary,
        **result,
    }


def make_figure(report: dict, output: Path) -> None:
    """Plot simulated learning and its separate exact reference."""
    curve = [row for row in report["ideal"] if row["series"] == "learning"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    episodes = [row["config"]["episodes"] for row in curve]
    axes[0].plot(
        episodes,
        [row["exact_mean_return"] for row in curve],
        color="#164b7b",
        label="Exact independent reference",
    )
    axes[0].errorbar(
        episodes,
        [row["summary"]["mean_return"] for row in curve],
        yerr=[1.96 * row["summary"]["standard_error"] for row in curve],
        fmt="o",
        color="#00887d",
        label="Aer simulation, approximate 95% interval",
    )
    axes[0].axhline(1.25, color="gray", linestyle="--", label="Uniform policy: 1.25")
    axes[0].axhline(3, color="gray", linestyle=":", label="Optimal policy: 3")
    axes[0].set(
        title="Learning occurs inside each circuit shot",
        xlabel="Training episodes per independent learner",
        ylabel="Mean frozen-policy evaluation return (task points)",
        ylim=(0.5, 3.25),
    )
    axes[0].legend(fontsize=7, loc="lower right")
    controls = [
        row for row in report["ideal"] if row["series"] in ("frozen", "no_bootstrap")
    ]
    last = curve[-1]
    compared = [last, *controls]
    axes[1].bar(
        ["Learning", "Frozen table", "No bootstrap"],
        [row["summary"]["mean_return"] for row in compared],
        yerr=[1.96 * row["summary"]["standard_error"] for row in compared],
        color=["#00887d", "#8393a3", "#c28b35"],
        capsize=4,
    )
    axes[1].set(
        title=f"Causal controls after {episodes[-1]} episodes",
        ylabel="Mean evaluation return (task points)",
        ylim=(0, 3.25),
    )
    figure.suptitle("Synthetic deterministic MDP — simulated results")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    """Run the declared suite; print progress after each completed condition."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--noise-shots", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--max-episodes", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("results/validation"))
    parser.add_argument("--skip-noise", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    horizons = sorted({0, 1, 2, 4, 8, args.max_episodes})
    horizons = [value for value in horizons if value <= args.max_episodes]
    report = {
        "interpretation": "Synthetic simulations; no real hardware execution.",
        "versions": versions(),
        "seed": args.seed,
        "ideal": [],
        "noise": [],
        "limitations": [
            "No real hardware, quantum speedup, or GPU benchmark established.",
            "Noise scenarios omit unmodeled crosstalk and leakage.",
            "Confidence intervals are normal approximations over independent shots.",
            "Frozen/no-bootstrap controls differ in gate count; noise comparisons "
            "are descriptive and not matched-duration causal estimates.",
        ],
    }
    cases = [("learning", Experiment(episodes=k)) for k in horizons]
    cases.extend(
        [
            ("frozen", Experiment(episodes=args.max_episodes, learning_enabled=False)),
            (
                "no_bootstrap",
                Experiment(episodes=args.max_episodes, bootstrap_enabled=False),
            ),
        ]
    )
    for quit_action, good_action in [(0, 0), (1, 0), (1, 1)]:
        cases.append(("permutation", Experiment(4, quit_action, good_action)))
    for series, config in cases:
        row = evaluate(config, args.shots, args.seed)
        row["series"] = series
        report["ideal"].append(row)
        print(
            f"{series} {asdict(config)}: mean={row['summary']['mean_return']:.4f}, "
            f"exact={row['exact_mean_return']:.4f}, "
            f"TV={row['joint_total_variation']:.4f}",
            flush=True,
        )
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for k in sorted({0, 1, 4, args.max_episodes}):
        _, profile = profile_ibm_target(build_circuit(Experiment(episodes=k)))
        profile["episodes"] = k
        report.setdefault("ibm_profiles", []).append(profile)
    if not args.skip_noise:
        for k in [0, 4, args.max_episodes]:
            for delay in [0.0, 1.0]:
                config = Experiment(episodes=k, memory_exposure=delay > 0)
                noise = NoiseSettings(memory_delay_us=delay)
                result = execute_simulator(
                    build_circuit(config),
                    shots=args.noise_shots,
                    seed=args.seed,
                    noise=noise,
                )
                summary = summarize_counts(result.pop("counts"), config.task)
                report["noise"].append(
                    {
                        "config": asdict(config),
                        "kind": "synthetic native-CX noise",
                        "summary": summary,
                        **result,
                    }
                )
                print(
                    f"Noise K={k}, memory={delay}us: {summary['mean_return']:.4f}",
                    flush=True,
                )
                (args.output / "report.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    make_figure(report, args.output / "learning.png")
    print(f"Saved {args.output / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
