"""Validate and archive bounded ideal runs at a public IBM target's capacity."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

from qiskit_aer import AerSimulator

from qpu_rl import __version__
from qpu_rl.execution import versions
from qpu_rl.large_circuit import LargeExperiment, summarize_large_counts
from qpu_rl.large_reference import expected_metrics


def _require(condition: bool, message: str) -> None:
    """Reject inconsistent evidence before writing a reviewed archive."""
    if not condition:
        raise ValueError(message)


def validate_condition(row: dict[str, Any], target: dict[str, Any]) -> None:
    """Check raw counts, exact expectations, target width, and device boundary.

    Failure and timeout rows remain in the report without fabricated outcomes.
    These checks test consistency. They do not turn an ideal result into a
    hardware measurement or require a sampled estimate to equal its expectation.
    """
    if row["status"] != "completed":
        return
    result = row["result"]
    config = LargeExperiment(**result["config"])
    n = config.system_qubits
    _require(
        row["case"]
        == {
            "policy_bits": config.policy_bits,
            "system_qubits": n,
            "episodes": config.episodes,
            "learning_enabled": config.learning_enabled,
        },
        "Condition label disagrees with the executed configuration.",
    )
    output_bits = n + config.policy_bits * (n - 1)
    _require(
        sum(result["counts"].values()) == row["shots"] == result["shots"],
        "Shot totals disagree.",
    )
    _require(
        all(len(key.replace(" ", "")) == output_bits for key in result["counts"]),
        "Classical output layout disagrees with the logical registers.",
    )
    _require(
        summarize_large_counts(result["counts"], config) == result["summary"],
        "Stored summary disagrees with independently decoded raw counts.",
    )
    _require(
        result["host_training_feedback_calls"] == 0
        and result["sampler_submissions"] == 1,
        "The report does not satisfy the resident execution boundary.",
    )
    _require(result["noise_enabled"] is False, "Expected an ideal simulation.")
    _require(result["target_fitted"] is True, "Expected a fitted target run.")
    _require(result["target_assumption"] == target, "Target metadata disagree.")
    profile = result["target"]
    _require(
        profile["target_selection"] == target
        and profile["instruction_compatible"]
        and not profile["unsupported_instructions"],
        "The selected target is not instruction-compatible.",
    )
    _require(
        config.total_qubits
        <= result["resources"]["width"]
        <= target["programming_capacity"],
        "Compiled width is outside the logical/target capacity bounds.",
    )
    _require(
        result["boundary"]["learned_memory_qubits"] == config.policy_bits * (n - 1),
        "Persistent learned memory count disagrees with configuration.",
    )
    exact = expected_metrics(
        n,
        config.episodes,
        good_actions=config.good_actions,
        learning_enabled=config.learning_enabled,
        invert_reward=config.invert_reward,
        policy_bits=config.policy_bits,
    )
    _require(exact == row["exact"], "Independent exact references disagree.")
    _require(
        math.isclose(
            float(Fraction(exact["global_fidelity"])),
            row["expected_fidelity"],
            rel_tol=1e-14,
        ),
        "Stored exact fidelity is inconsistent.",
    )


def make_document(report: dict[str, Any]) -> str:
    """Describe target assumptions, actual ideal runs, and reproducible commands."""
    target = report["target"]
    capacity = target["programming_capacity"]
    compact_n = capacity // 2
    confidence_n = (capacity - 1) // 3
    completed = sum(row["status"] == "completed" for row in report["conditions"])
    shots = sorted({row["shots"] for row in report["conditions"]})
    deadlines = sorted({row["timeout_seconds"] for row in report["conditions"]})
    lines = [
        "# Largest IBM target: resident environment and model",
        "",
        f"Review date: {report['date']}. Project version: {__version__}.",
        "All sampled outcomes below are ideal simulator results.",
        "",
        "## Target assumption and access",
        "",
        "IBM's public fleet lists 156 programmable qubits on Heron systems.",
        "The platform's separate physical-qubit figure is not a circuit budget.",
        "The Qiskit Advocate FAQ describes tier-dependent compute access.",
        "It does not establish the user's entitlement to a specific processor.",
        "No account was queried and no real QPU job was submitted.",
        "",
        "Sources checked on 2026-11-05: [IBM public compute fleet]",
        "(https://quantum.cloud.ibm.com/computers?system=&type=Heron) and",
        "[IBM Qiskit Advocate FAQ]",
        "(https://www.ibm.com/downloads/documents/us-en/12f5a71116cdc15e).",
        "",
        f"This study uses `{target['fake_class']}` from the locked Runtime SDK.",
        f"Its bundled calibration date is `{target['snapshot_date']}`.",
        "It is an offline snapshot. It is not a live calibration or access check.",
        "The `largest` alias selects the widest member of the curated installed",
        "snapshot set. Ties select Kingston in a stable order. It does not discover",
        "future IBM systems. Named aliases include `kingston`, `boston`, `aachen`,",
        "`fez`, `torino`, and `nighthawk`. Account access remains unverified.",
        "",
        "## Use case and width budget",
        "",
        "Each controller calibrates one neighboring entangler with Bell probes.",
        "Reward is a flag computed from the quantum probe state. Gates consume",
        "that flag and update persistent policy memory. Python does not read",
        "rewards, select actions, or change learned memory during a shot.",
        "The learned edge policies then assemble a GHZ state across the system.",
        "Inverse GHZ preparation measures exact global target fidelity, including",
        "phase coherence. This terminal verification consumes the prepared state.",
        "",
        "| Controller | System | Learned memory | Shared work/reward | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Compact one-bit fail-switch | {compact_n} | {compact_n - 1} | 1 | "
        f"{2 * compact_n} |",
        f"| Two-bit confidence | {confidence_n} | {2 * (confidence_n - 1)} | 3 | "
        f"{3 * confidence_n + 1} |",
        "",
        "The total widths are 2N and 3N+1, where N is the system-qubit count.",
        f"The two-bit model has {capacity - (3 * confidence_n + 1)} unused qubits.",
        f"Neither model can add a system qubit within this {capacity}-qubit budget.",
        "These are",
        "finite-state local controllers, not neural networks or a global RL model.",
        "",
        "## Completed native-circuit ideal simulations",
        "",
        f"Shot counts used: {shots}; simulator/transpiler seed: {report['seed']}.",
        "Each shot is an independent full training/evaluation run.",
        "K is the number of probes per edge.",
        "K=0 freezes the initial policy and gives the untrained baseline.",
        f"K=8 enables learning. Completed conditions: {completed} of "
        f"{len(report['conditions'])}.",
        f"Declared condition deadlines in seconds: {deadlines}.",
        "No outcomes were selected after sampling.",
        "",
        "| Controller | N | K | Passes/shots | Sample fidelity | 95% Wilson | Exact |",
        "| --- | ---: | ---: | --- | ---: | --- | ---: |",
    ]
    for row in report["conditions"]:
        case = row["case"]
        label = "Compact" if case["policy_bits"] == 1 else "Confidence"
        if row["status"] != "completed":
            lines.append(
                f"| {label} | {case['system_qubits']} | {case['episodes']} | "
                f"{row['status']} | — | — | {row['expected_fidelity']:.6f} |"
            )
            continue
        summary = row["result"]["summary"]
        low, high = summary["fidelity_wilson_95_percent_interval"]
        lines.append(
            f"| {label} | {case['system_qubits']} | {case['episodes']} | "
            f"{summary['global_target_projection_successes']}/{row['shots']} | "
            f"{summary['observed_ghz_fidelity']:.6f} | {low:.4f}–{high:.4f} | "
            f"{row['expected_fidelity']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Fidelity is dimensionless. The exact values use an independent rational",
            "Markov reference. The sampled values have finite-shot uncertainty.",
            "The intervals are pointwise. Passing 64/64 checks does not establish",
            "perfect fidelity. The baselines have different circuit durations and",
            "are suitable ideal initial-policy comparisons, not matched noisy",
            "causal controls. The two learned modes also use different model rules.",
            "",
            "Each circuit was transpiled to the snapshot's native instructions",
            "before ideal MPS simulation. MPS uses no forced bond-dimension cap.",
            "The default numerical truncation threshold is 1e-16. The task has",
            "structured low entanglement. This is not arbitrary many-body scaling.",
            "",
            "| Controller | K | Active physical | CZ gates | Depth | Min ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["conditions"]:
        if row["status"] != "completed":
            continue
        case = row["case"]
        profile = row["result"]["target"]
        resource = profile["resources"]
        label = "Compact" if case["policy_bits"] == 1 else "Confidence"
        duration = 1000 * profile["duration_lower_bound_seconds"]
        lines.append(
            f"| {label} | {case['episodes']} | {resource['active_qubits']} | "
            f"{resource['operations'].get('cz', 0):,} | {resource['depth']:,} | "
            f"{duration:.3f} |"
        )
    lines.extend(
        [
            "",
            f"The selected target has {capacity} programmable qubits. The resource",
            "reports retain the compiled physical register width in each case.",
            "Active width counts qubits touched by compiled operations. The frozen",
            "circuits can leave reward/update work inactive. They still measure all",
            "system and learned memory outputs. Times are instruction-duration",
            "lower bounds. They exclude controller latency and server additions.",
            "They are not measured QPU times or performance comparisons.",
            "",
            "The trained native circuits have tens of thousands of CZ gates.",
            "No full-noise or live-hardware result supports reliable learning at",
            "these depths. Target compatibility and ideal correctness are separate",
            "from useful execution on today's noisy processors.",
            "",
            "## Reproduction and later hardware transition",
            "",
            "Use the locked Python 3.12 environment from the repository root:",
            "",
            "```bash",
            "uv sync --locked",
            "uv run python scripts/run_advocate_target.py --shots 64 --timeout 180",
            "uv run python scripts/archive_advocate_results.py",
            "uv run python scripts/create_large_notebook.py",
            "uv run python scripts/execute_notebook.py "
            "notebooks/02_many_qubit_control.ipynb",
            "```",
            "",
            "Add `--resume` to reuse completed conditions with matching snapshot",
            "and SDK versions. Failures and timeouts remain visible in raw reports.",
            "For a single fit:",
            "",
            "```bash",
            "uv run python -m qpu_rl.large_cli --fit-target --target-name largest \\",
            "  --policy-bits 1 --episodes 8 --shots 64 --target-ideal",
            "```",
            "",
            "Use `--policy-bits 2` for the confidence model.",
            "The CLI defaults to the largest curated target. Shared legacy helper",
            "APIs still default to Torino. Use `--target-name torino` to reproduce",
            "the archived v0.3 native run explicitly.",
            "",
            "A later real run uses the same circuit builder and shared execution",
            "adapter. Select a verified live backend with `--backend-name` and",
            "provide an explicit system size after checking that backend. The",
            "`--fit-target` and `--target-ideal` options refer to offline snapshots",
            "and cannot be combined with live execution. Current calibration,",
            "instruction limits, plan access, and noise must be assessed first.",
            "No real run was requested or performed here.",
            "",
            "## Evidence provenance and limits",
            "",
            "The machine-readable [reviewed summary](advocate-summary.json) retains",
            "all four raw results, counts, circuit hashes, settings, package",
            "versions, snapshot property hashes, and consistency checks. Its source",
            "hashes describe archive time, not an unrecorded execution-time hash.",
            "Raw reports remain unchanged under ignored `results/advocate_target/`.",
            "The previous [Torino scaling report](large-systems.md) and its timed-out",
            "confidence stress case remain separate. No external dataset is used.",
            "",
            "This demonstrates a resident finite-state learning workflow in ideal",
            "Qiskit simulation and offline IBM-target compilation. It does not",
            "establish arbitrary large-model training, a speed advantage over",
            "CPU/GPU systems, noise robustness, or account entitlement.",
        ]
    )
    # Keep Markdown link destinations adjacent to their labels.
    return (
        "\n".join(lines)
        .replace("[IBM public compute fleet]\n(", "[IBM public compute fleet](")
        .replace("[IBM Qiskit Advocate FAQ]\n(", "[IBM Qiskit Advocate FAQ](")
        + "\n"
    )


def main() -> None:
    """Archive reviewed evidence without changing its source reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("results/advocate_target/report.json")
    )
    args = parser.parse_args()
    report = json.loads(args.input.read_text())
    _require(
        report["versions"] == versions(),
        "Archive review requires the recorded Python and SDK versions.",
    )
    for row in report["conditions"]:
        validate_condition(row, report["target"])
    report["project_version_at_archive"] = __version__
    simulator_options = AerSimulator(method="matrix_product_state").options
    report["simulator_defaults_checked_at_archive"] = {
        "source": "Installed locked Aer options; same SDK versions as saved runs.",
        "matrix_product_state_truncation_threshold": (
            simulator_options.matrix_product_state_truncation_threshold
        ),
        "matrix_product_state_max_bond_dimension": (
            simulator_options.matrix_product_state_max_bond_dimension
        ),
    }
    report["raw_report_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    source_paths = [
        *sorted(Path("src/qpu_rl").glob("*.py")),
        Path("scripts/run_advocate_target.py"),
        Path(__file__).relative_to(Path.cwd()),
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]
    report["source_sha256_at_archive"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    }
    report["consistency_review"] = {
        "completed_conditions": sum(
            row["status"] == "completed" for row in report["conditions"]
        ),
        "checks": [
            "raw shot totals and output register layout",
            "count decoding agrees with stored summary",
            "independent exact reference agrees with stored expectation",
            "one submission and no host feedback per condition",
            "native instruction compatibility and target capacity",
            "persistent model memory and offline target metadata",
        ],
        "hardware_validation": False,
        "statistical_equivalence_claim": False,
    }
    Path("docs/advocate-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    Path("docs/advocate-target.md").write_text(make_document(report))
    print("Archived target evidence and validated all completed conditions.")


if __name__ == "__main__":
    main()
