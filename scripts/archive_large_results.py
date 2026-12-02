"""Archive many-qubit results without changing or discarding raw run reports."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from qpu_rl.large_reference import expected_metrics


def main() -> None:
    """Combine bounded runs, exact expectations, and target profiles for review."""
    directory = Path("results/large_scaling")
    report = json.loads((directory / "report.json").read_text())
    for filename, series in [
        ("compact64.json", "compact_scale"),
        ("compact64-baseline.json", "compact_baseline"),
        ("compact64-native.json", "target_ideal"),
    ]:
        if not (directory / filename).exists():
            continue
        result = json.loads((directory / filename).read_text())
        config = result["config"]
        exact = expected_metrics(
            config["system_qubits"],
            config["episodes"],
            policy_bits=1,
            learning_enabled=config["learning_enabled"],
            invert_reward=config["invert_reward"],
        )
        report["conditions"].append(
            {
                "case": {
                    "series": series,
                    "n": config["system_qubits"],
                    "episodes": config["episodes"],
                    "policy_bits": 1,
                    "freeze": not config["learning_enabled"],
                },
                "status": "completed",
                "shots": result["summary"]["shots"],
                "result": result,
                "exact": exact,
                "expected_fidelity": float(Fraction(exact["global_fidelity"])),
            }
        )
    report["target_profiles"] = json.loads(
        (directory / "target-profiles.json").read_text()
    )
    report["project_version"] = "0.3.0"
    report["date"] = "2026-11-04"
    report["source_sha256_at_archive"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [*sorted(Path("src/qpu_rl").glob("*.py")), Path("uv.lock")]
    }
    report["limitations"] = [
        "Local Bell-probe training followed by global assembly; not unrestricted "
        "end-to-end many-body reinforcement learning.",
        "The learned model is a collection of one- or two-bit controllers, not "
        "a large neural network.",
        "MPS is efficient here because the task is structured with low "
        "entanglement; no arbitrary many-body scaling or quantum advantage claim.",
        "Ideal simulation only. Full noise, current live calibration, real QPU "
        "execution, and CPU/GPU speed advantage are unvalidated.",
        "The first 64-system two-bit attempt exceeded 180 seconds without "
        "outcomes. A 16-shot retry completed; that sparse estimate is lower "
        "than the exact expectation and needs more samples for assessment.",
        "Wilson intervals are pointwise, not simultaneous coverage guarantees.",
        "Inverse-target verification is destructive and its gate cost is included.",
    ]
    for row in report["conditions"]:
        if row["status"] != "completed":
            continue
        result = row["result"]
        config = result["config"]
        bits = config.get("policy_bits", 2)
        expected_width = (
            config["system_qubits"]
            + bits * (config["system_qubits"] - 1)
            + (3 if bits == 2 else 1)
        )
        if row["case"]["series"] == "target_ideal":
            # Target transpilation expands the physical register and routes
            # logical bits, while retaining the original classical outputs.
            assert result["resources"]["width"] >= expected_width
            assert result["target"]["instruction_compatible"]
        else:
            assert result["resources"]["width"] == expected_width
        expected_output_bits = config["system_qubits"] + bits * (
            config["system_qubits"] - 1
        )
        assert all(
            len(bitstring.replace(" ", "")) == expected_output_bits
            for bitstring in result["counts"]
        )
        assert sum(result["counts"].values()) == row["shots"]
        assert result["host_training_feedback_calls"] == 0
        assert result["sampler_submissions"] == 1
    Path("docs/large-summary.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Many-qubit system and model scaling",
        "",
        "Date: 2026-11-04. Version: 0.3.0. All outcomes are ideal simulations.",
        "",
        "This is the historical Torino scaling assessment. The subsequent 156-qubit",
        "FakeKingston runs are in the [largest-target report](advocate-target.md).",
        "The original outcomes, timeout, and snapshot profiles remain separate.",
        "",
        "## What grows",
        "",
        "The system has N physical-state qubits and N-1 learned edge controllers.",
        "The confidence model stores two bits per edge and uses 3N+1 total qubits.",
        "The compact fail-switch model stores one bit per edge and uses 2N total.",
        "These are persistent learned memory bits, not padding or inactive ancillas.",
        "The reward comes from a physical Bell-state probe. Training keeps policy",
        "and environment on qubits. The host constructs a circuit and reads final",
        "results. Each shot is a complete independent training and evaluation run.",
        "",
        "## Task and scope",
        "",
        "Each edge chooses between CX and CZ. The correct action-label mapping",
        "alternates across edges and is hidden from the learning rule. Bell probes",
        "succeed with probability 1 for CX and 1/4 for CZ. The controller updates",
        "only from that quantum reward flag. It never receives the mapping.",
        "",
        "After local training, the policy assembles a chain GHZ state. Inverse GHZ",
        "preparation followed by an all-zero measurement samples exact global",
        "target fidelity. This detects phase coherence, not only Z correlations.",
        "Verification consumes the prepared state. This task calibrates local",
        "controls; it does not learn an arbitrary global quantum program.",
        "",
        "## Completed runs and time limits",
        "",
        "The main sizes used 128 shots, seed 1729, and a 180-second per-condition",
        "budget. The compact 64 case used 64 shots. The two-bit 64 case timed out",
        "at 64 shots and completed a separately declared 16-shot retry. Both",
        "attempts remain in the archived data. No outcomes were postselected.",
        "",
        "| Series | N | Bits/edge | K | Shots | Status | Sample F | Exact F |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in report["conditions"]:
        case = row["case"]
        observed = (
            f"{row['result']['summary']['observed_ghz_fidelity']:.4f}"
            if row["status"] == "completed"
            else "—"
        )
        lines.append(
            f"| {case['series']} | {case['n']} | {case.get('policy_bits', 2)} | "
            f"{case['episodes']} | {row['shots']} | {row['status']} | {observed} | "
            f"{row['expected_fidelity']:.4f} |"
        )
    lines.extend(
        [
            "",
            "F is dimensionless GHZ target fidelity. K is training probes per edge.",
            "Exact expectations come from an independent rational Markov reference.",
            "The 16-shot confidence-model pilot at N=64 is imprecise and lower than",
            "its expectation. More samples are needed to assess that discrepancy.",
            "It is not the primary compact-model evidence. Pointwise 95% intervals",
            "do not guarantee coverage of every condition in a collection.",
            "",
            "![Ideal scaling and sampled uncertainty](../assets/large_scaling.png)",
            "",
            "The compact N=64 run passed all 64 target projections. Its 95% Wilson",
            "interval is 0.9434–1.0000; this does not establish perfect fidelity.",
            "Its frozen initial policy passed 15/64 projections (0.2344), consistent",
            "with the ideal baseline 0.25. Reward-inversion and phase controls are",
            "reported separately. A phase-flipped all-correct state has fidelity zero.",
            "A separate target_ideal row, when present, executes the IBM-transpiled",
            "circuit in Aer. It tests ideal portability and still uses no hardware.",
            "",
            "## IBM snapshot assessment",
            "",
            "Profiles use FakeTorino's bundled 2025-02-26 calibration. They require no",
            "account or live QPU. Every completed profile passed instruction checks.",
            "Times below are instruction-duration lower bounds; they omit controller",
            "overhead and are not measured hardware times. Routing adds qubits.",
            "",
            "| N | Bits/edge | Circuit width | Target status | Active | CZ | Min ms |",
            "| ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for case in report["target_profiles"]["cases"]:
        gates = case.get("native_gates") or {}
        duration = case.get("duration_lower_bound_seconds")
        lines.append(
            f"| {case['system_qubits']} | {case.get('policy_bits', 2)} | "
            f"{case['required_circuit_qubits']} | {case['status']} | "
            f"{case.get('active_physical_qubits', '—')} | {gates.get('cz', '—')} | "
            f"{1000 * duration:.3f} |"
            if duration is not None
            else f"| {case['system_qubits']} | {case.get('policy_bits', 2)} | "
            f"{case['required_circuit_qubits']} | {case['status']} | — | — | — |"
        )
    lines.extend(
        [
            "",
            "The compact 64-system case fits and compiles, but 29,325 CZ gates and",
            "a 4.496 ms lower bound remain serious practical costs. No full noise or",
            "hardware learning conclusion follows from instruction compatibility.",
            "",
            "## Validation and reproduction",
            "",
            "Component tests exhaust the finite policy updates and physical reward",
            "probabilities. Independent small-system statevector checks cover every",
            "action pattern through five qubits. Integration compares sampled policy",
            "marginals and global fidelity with the exact reference. Phase-flip and",
            "incoherent-mixture controls also run on a full 64-system-qubit register.",
            "The original seven slow tabular integration cases were not rerun because",
            "their implementation was unchanged. Other original regression tests ran.",
            "",
            "The notebook reads this reviewed evidence, recomputes expectations, and",
            "executes a fresh small circuit from a clean kernel. See TODO for actual",
            "test counts, notebook execution, and figure inspection status.",
            "",
            "Reproduction commands and limits are in README. `run_large_scaling.py`",
            "supports bounded retries with `--resume`; `large_cli` runs the compact",
            "64-qubit case with `--policy-bits 1`. `profile_large_targets.py` assesses",
            "the snapshot and has an append option for the compact 64 target profile.",
            "",
            "## Outstanding work",
            "",
            "Full noise, schedule-dependent memory relaxation, live calibration,",
            "hardware execution, and CPU/GPU speed comparison remain unvalidated.",
            "MPS efficiency depends on low-entanglement structure. The controller",
            "family is a finite policy rather than unrestricted many-body RL.",
            "The sparse N=64 confidence-model estimate needs more statistical work.",
            "",
            "## Sources",
            "",
            "- [Aer MPS method](https://qiskit.github.io/qiskit-aer/tutorials/7_matrix_product_state_method.html)",
            "- [IBM local testing](https://quantum.cloud.ibm.com/docs/en/guides/local-testing-mode)",
            "- The exact task and gates are specified in `large-system-contract.md`.",
        ]
    )
    Path("docs/large-systems.md").write_text("\n".join(lines) + "\n")
    print("Archived docs/large-summary.json and docs/large-systems.md")


if __name__ == "__main__":
    main()
