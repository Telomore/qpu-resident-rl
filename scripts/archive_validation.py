"""Archive reviewed small evidence from reproducible generated reports."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from run_validation import make_figure

from qpu_rl.circuit import Experiment, build_circuit
from qpu_rl.execution import profile_ibm_target


def main() -> None:
    """Validate evidence completeness and create the notebook's reviewed inputs."""
    path = Path("results/validation/report.json")
    report = json.loads(path.read_text())
    # Keep completed partial native-noise rows even when the full grid stopped.
    # These pilots can differ in optimization level and are not the primary
    # controlled memory sensitivity below.
    report.setdefault("preliminary_native_noise", report.get("noise", []))
    backup = Path("results/validation/report-before-archive.json")
    if not backup.exists():
        shutil.copyfile(path, backup)
    if len(report["ideal"]) != 11:
        raise RuntimeError(
            "Expected six learning, two ablation, three permutation rows."
        )
    if not all(row["summary"]["trajectory_agreement"] == 1 for row in report["ideal"]):
        raise RuntimeError("An ideal trajectory disagrees with the task.")
    if "ibm_profiles" not in report:
        report["ibm_profiles"] = []
        for k in [0, 1, 4, 16]:
            _, profile = profile_ibm_target(build_circuit(Experiment(episodes=k)))
            profile["episodes"] = k
            report["ibm_profiles"].append(profile)
    if not all(p["instruction_compatible"] for p in report["ibm_profiles"]):
        raise RuntimeError("An IBM target compilation is incompatible.")
    report["noise_sensitivity"] = json.loads(
        Path("results/noise-final/assessment.json").read_text()
    )
    report["target_pilots"] = {
        p.stem: json.loads(p.read_text())
        for p in sorted(Path("results/target_pilots").glob("*.json"))
    }
    report["source_sha256_at_archive"] = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*sorted(Path("src/qpu_rl").glob("*.py")), Path("uv.lock")]
    }
    report["validation"] = {
        "nonintegration_pytest": "99 passed in 40.97 seconds",
        "integration": (
            "All seven final cases passed across runs. The first six sampled "
            "cases passed; two shortened control cases and the memory check "
            "were then separately rerun after test-only changes."
        ),
        "statistical_integration_bound": "99 percent Weissman total variation bound",
        "browser_preview": "Local file preview blocked by browser URL policy.",
        "images": "Logo, update equation, and learning figure inspected as PNGs.",
    }
    report["noise"] = []
    report["limitations"].extend(
        [
            "Full FakeTorino calibration-noise baseline stopped without results; "
            "four-episode full-noise condition not run.",
            "Memory sensitivity omits gate depolarization. Its 64-shot scenarios "
            "cannot resolve small differences between memory exposure settings.",
            "The initial combined runner's heavy native noise stage was interrupted; "
            "the separate bounded runner supplies completed noise evidence.",
            "No matched-duration noisy ablation, current live calibration, CPU/GPU "
            "speed comparison, or real QPU experiment was performed.",
        ]
    )
    report["limitations"] = list(dict.fromkeys(report["limitations"]))
    make_figure(report, Path("assets/learning.png"))
    Path("docs/validation-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.copyfile("assets/learning.png", "results/validation/learning.png")
    path.write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Validation report",
        "",
        "Date: 2026-11-04. Project version: 0.2.0.",
        "",
        "All measured outcomes below are simulated. No quantum hardware was used.",
        "The environment, policy, table, and updates execute inside each circuit.",
        "Each shot is an independent complete training run.",
        "Superseded pilot observations are listed in `preliminary-runs.md`.",
        "",
        "## Ideal learning and causal controls",
        "",
        "The main suite used 512 shots per condition and seed 1729. The exact",
        "reference propagates rational probabilities independently of circuit code.",
        "All recorded ideal evaluation trajectories matched the frozen task.",
        "",
        "| Series | Episodes | Labels | Sample mean | Exact mean | Joint TV |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for row in report["ideal"]:
        config = row["config"]
        lines.append(
            f"| {row['series']} | {config['episodes']} | "
            f"{config['quit_action']}/{config['good_action']} | "
            f"{row['summary']['mean_return']:.4f} | "
            f"{row['exact_mean_return']:.4f} | {row['joint_total_variation']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Returns use dimensionless task points. TV is total variation between",
            "sampled and exact joint final-Q/return distributions. It is a numerical",
            "diagnostic, not a hardware fidelity measure.",
            "",
            "![Simulated learning and controls](../assets/learning.png)",
            "",
            "The learning curve supports the placement demonstration in ideal",
            "simulation. Frozen-table and no-bootstrap results support learning and",
            "delayed credit propagation. They do not establish quantum advantage.",
            "",
            "## IBM target resource assessment",
            "",
            "The bundled FakeTorino snapshot is dated 2025-02-26. It is historical,",
            "not a current live calibration. Every compiled instruction passed target",
            "support checks. Duration estimates omit controller latency and additional",
            "server operations. They are lower bounds, not measured hardware times.",
            "",
            "| Episodes | Active qubits | Two-qubit gates | Depth | "
            "Duration lower bound (ms) |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for profile in report["ibm_profiles"]:
        resource = profile["resources"]
        lines.append(
            f"| {profile['episodes']} | {resource['active_qubits']} | "
            f"{resource['two_qubit_gates']} | {resource['depth']} | "
            f"{1000 * profile['duration_lower_bound_seconds']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The 19-qubit algorithm can use more active physical qubits after routing",
            "and synthesis. These costs are a practical limitation. They do not",
            "establish reliable hardware learning by changing only a backend name.",
            "",
            "K=0 and K=4 target-compiled circuits also ran ideally for 32 shots each.",
            "Both had full trajectory agreement. Their small samples test portability.",
            "Compiled QPY hashes and calibration properties hashes are archived.",
            "",
            "## Noise assessment and limits",
            "",
            "The full backend-derived calibration-noise baseline was stopped without",
            "results during a bounded attempt. The longer condition was not run. This",
            "provides no evidence for or against noisy-task performance.",
            "",
            "The completed sensitivity used 64 shots, seed 1729, reset failure 0.001,",
            "readout error 0.01, and zero gate depolarization. Optional table exposure",
            "uses T1=200 microseconds and T2=150 microseconds. Both exposure settings",
            "use optimization level zero. This is not full calibrated hardware noise.",
            "",
            "| Episodes | Exposure (us/step) | Measured mean | "
            "Nominal mean | Trajectory agreement |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for condition in report["noise_sensitivity"]["conditions"]:
        if condition["status"] != "completed":
            continue
        summary = condition["result"]["summary"]
        lines.append(
            f"| {condition['episodes']} | {condition['memory_delay_us']} | "
            f"{summary['mean_return']:.4f} | {summary['mean_nominal_return']:.4f} | "
            f"{summary['trajectory_agreement']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Nominal-action return is recomputed from logged actions under the ideal",
            "task. Measured reward can be corrupted. All shots remain in the report.",
            "These small samples cannot resolve the extra memory exposure effect.",
            "The apparent ordering of the two K=16 means must not be interpreted as",
            "improved learning from additional relaxation.",
            "",
            "## Checks and reproduction",
            "",
            "- `uv sync --offline --quiet`: passed after the initial online sync.",
            "- `uv run --no-sync pytest -q --ignore=tests/test_integration.py`: "
            "99 passed.",
            "- Seven final integration cases passed across the documented worker runs.",
            "  Joint distributions use a predeclared 99% Weissman TV bound.",
            "- `uv run --no-sync ruff check .`: passed.",
            "- Clean notebook execution and HTML export are recorded in the checklist.",
            "- Equation and figure PNGs were inspected. HTML preview was blocked",
            "  by the local-file URL policy; no workaround was attempted.",
            "",
            "Use `scripts/run_validation.py --shots 512 --max-episodes 16 "
            "--skip-noise`",
            "for the ideal suite. The original combined run completed that stage; its",
            "heavy native-noise stage was interrupted. Run the separate",
            "`scripts/run_noise_assessment.py --shots 64 --timeout 150 --skip-full`",
            "for the completed component-noise protocol. See README for target pilots.",
            "",
            "## Outstanding evidence",
            "",
            "Full calibration-noise robustness, scheduled idle noise, matched-duration",
            "noisy controls, current hardware calibration, real QPU execution, and",
            "CPU/GPU performance comparison remain unvalidated. The live adapter",
            "was exercised only through a local backend substitute. The current result",
            "is a validated ideal simulator demonstration with hardware cost limits.",
        ]
    )
    Path("docs/validation.md").write_text("\n".join(lines) + "\n")
    print(
        "Archived docs/validation-summary.json, docs/validation.md, assets/learning.png"
    )


if __name__ == "__main__":
    main()
