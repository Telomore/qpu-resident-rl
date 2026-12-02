"""Run bounded many-qubit scaling and retain completed conditions and failures."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from qpu_rl.execution import versions
from qpu_rl.large_reference import expected_metrics


def main() -> None:
    """Execute complete circuits as independent subprocesses with time limits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--large-shots", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/large_scaling"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [{"series": "learning", "n": 8, "episodes": k} for k in [0, 1, 2, 4, 8, 16]]
    cases.extend({"series": "scale", "n": n, "episodes": 8} for n in [16, 32, 64])
    cases.extend(
        [
            {"series": "frozen", "n": 8, "episodes": 8, "freeze": True},
            {"series": "inverted_reward", "n": 8, "episodes": 8, "invert": True},
            {"series": "phase_control", "n": 8, "episodes": 16, "phase": True},
        ]
    )
    report = {
        "scope": "Ideal quantum simulation; no hardware jobs or full-noise validation.",
        "task": "Local entangler calibration followed by global GHZ assembly",
        "versions": versions(),
        "seed": 1729,
        "timeout_seconds_per_condition": args.timeout,
        "conditions": [],
    }
    report_path = args.output / "report.json"
    if args.resume and report_path.exists():
        report = json.loads(report_path.read_text())
        if report["versions"] != versions() or report["seed"] != 1729:
            raise ValueError("Resume requires the same dependency versions and seed.")
    for index, case in enumerate(cases):
        shots = args.large_shots if case["n"] == 64 else args.shots
        if any(
            old["case"] == case
            and old["shots"] == shots
            and old["status"] == "completed"
            for old in report["conditions"]
        ):
            print(f"Reusing completed {case}, shots={shots}", flush=True)
            continue
        destination = args.output / f"condition-{index:02d}.json"
        command = [
            sys.executable,
            "-m",
            "qpu_rl.large_cli",
            "--system-qubits",
            str(case["n"]),
            "--episodes",
            str(case["episodes"]),
            "--shots",
            str(shots),
            "--output",
            str(destination),
        ]
        for option, flag in [
            ("freeze", "--freeze-learning"),
            ("invert", "--invert-reward"),
            ("phase", "--phase-flip"),
        ]:
            if case.get(option):
                command.append(flag)
        exact = expected_metrics(
            case["n"],
            case["episodes"],
            learning_enabled=not case.get("freeze", False),
            invert_reward=case.get("invert", False),
        )
        expectation = (
            0.25 * (1 - float(Fraction(exact["all_edges_correct_probability"])))
            if case.get("phase")
            else float(Fraction(exact["global_fidelity"]))
        )
        row = {
            "case": case,
            "shots": shots,
            "exact": exact,
            "expected_fidelity": expectation,
        }
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=args.timeout,
            )
            if completed.returncode:
                row.update(status="failed", error=completed.stderr[-4000:])
            else:
                result = json.loads(destination.read_text())
                row.update(status="completed", result=result)
                observed = result["summary"]["observed_ghz_fidelity"]
                print(
                    f"{case['series']} N={case['n']} K={case['episodes']}: "
                    f"F={observed:.4f}, exact={expectation:.4f}, "
                    f"width={result['resources']['width']}, "
                    f"seconds={result['execution_seconds']:.2f}",
                    flush=True,
                )
        except subprocess.TimeoutExpired:
            row.update(status="timeout")
        report["conditions"].append(row)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if row["status"] != "completed":
            print(f"{case}: {row['status']}", flush=True)


if __name__ == "__main__":
    main()
