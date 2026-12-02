"""Bounded ideal simulation at the verified public IBM programmable-qubit budget."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from qpu_rl.execution import versions
from qpu_rl.ibm_targets import max_system_qubits, resolve_snapshot, target_metadata
from qpu_rl.large_reference import expected_metrics


def main() -> None:
    """Retain completed native-ISA runs and explicit per-condition failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-name", default="largest")
    parser.add_argument("--shots", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/advocate_target"))
    args = parser.parse_args()
    if args.shots <= 0 or args.timeout <= 0:
        parser.error("shots and timeout must be positive")
    target = resolve_snapshot(args.target_name)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    report = {
        "date": "2026-11-05",
        "target": target_metadata(target),
        "versions": versions(),
        "seed": 1729,
        "access": {
            "advocate_entitlement_verified": False,
            "reason": (
                "Public fleet capacity verified; personal tier/account not queried."
            ),
            "hardware_jobs_submitted": 0,
        },
        "sources": [
            "https://quantum.cloud.ibm.com/computers?system=&type=Heron",
            "https://www.ibm.com/downloads/documents/us-en/12f5a71116cdc15e",
        ],
        "conditions": [],
    }
    if args.resume and report_path.exists():
        report = json.loads(report_path.read_text())
        if (
            report["target"] != target_metadata(target)
            or report["versions"] != versions()
        ):
            raise ValueError("Resume requires identical target snapshot and versions.")
    cases = [(1, 0, True), (1, 8, False), (2, 0, True), (2, 8, False)]
    for bits, episodes, frozen in cases:
        n = max_system_qubits(target.num_qubits, bits)
        case = {
            "policy_bits": bits,
            "system_qubits": n,
            "episodes": episodes,
            "learning_enabled": not frozen,
        }
        if any(
            row["case"] == case
            and row["shots"] == args.shots
            and row["status"] == "completed"
            for row in report["conditions"]
        ):
            continue
        filename = f"p{bits}-n{n}-k{episodes}-shots{args.shots}.json"
        output = args.output / filename
        command = [
            sys.executable,
            "-m",
            "qpu_rl.large_cli",
            "--fit-target",
            "--target-name",
            args.target_name,
            "--policy-bits",
            str(bits),
            "--episodes",
            str(episodes),
            "--shots",
            str(args.shots),
            "--target-ideal",
            "--output",
            str(output),
        ]
        if frozen:
            command.append("--freeze-learning")
        exact = expected_metrics(
            n, episodes, learning_enabled=not frozen, policy_bits=bits
        )
        row = {
            "case": case,
            "shots": args.shots,
            "exact": exact,
            "expected_fidelity": float(Fraction(exact["global_fidelity"])),
            "timeout_seconds": args.timeout,
        }
        try:
            child = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
            if child.returncode:
                row.update(status="failed", error=child.stderr[-4000:])
            else:
                result = json.loads(output.read_text())
                row.update(status="completed", result=result)
                summary = result["summary"]
                print(
                    f"P{bits} N={n} K={episodes}: "
                    f"F={summary['observed_ghz_fidelity']:.4f}, "
                    f"exact={row['expected_fidelity']:.4f}, "
                    f"physical_active={result['resources']['active_qubits']}",
                    flush=True,
                )
        except subprocess.TimeoutExpired:
            row.update(status="timeout", result=None)
        if row["status"] != "completed":
            print(f"P{bits} N={n} K={episodes}: {row['status']}", flush=True)
        report["conditions"].append(row)
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(report_path)


if __name__ == "__main__":
    main()
