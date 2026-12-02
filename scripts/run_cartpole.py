"""Run bounded resident CartPole simulations without host feedback during training."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from qpu_rl.cartpole_environment import model_spec
from qpu_rl.cartpole_reference import simulate_experiment
from qpu_rl.execution import versions


def _save(report: dict[str, Any], path: Path) -> None:
    """Keep completed and failed conditions if a later run is interrupted."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    """Execute predetermined conditions with an automatic per-condition deadline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("configs/cartpole.json"))
    parser.add_argument(
        "--group",
        choices=["primary", "aer", "target", "noise", "all"],
        default="primary",
    )
    parser.add_argument("--shots", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/cartpole"))
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if args.shots is not None:
        if args.shots <= 0:
            parser.error("shots must be positive")
        protocol["primary"]["shots"] = args.shots
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "report.json"
    source_paths = [
        *sorted(Path("src/qpu_rl").glob("cartpole_*.py")),
        Path("src/qpu_rl/basis_simulator.py"),
        Path("uv.lock"),
    ]
    fingerprints = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths
    }
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol": protocol,
        "model": model_spec(),
        "versions": versions(),
        "source_sha256": fingerprints,
        "conditions": [],
        "hardware_jobs_submitted": 0,
    }
    if args.resume and path.exists():
        report = json.loads(path.read_text())
        if report["versions"] != versions() or report["source_sha256"] != fingerprints:
            raise ValueError(
                "Resume requires identical SDK versions and circuit source."
            )
        if report["protocol"] != protocol:
            raise ValueError("Resume requires the same declared protocol.")

    primary = protocol["primary"]
    cases = []
    if args.group in ("primary", "all"):
        for episodes in primary["training_episodes"]:
            cases.append(
                {
                    "series": "learning",
                    "episodes": episodes,
                    "horizon": primary["horizon"],
                    "learning_enabled": True,
                    "simulator": "basis",
                    "shots": primary["shots"],
                    "timeout_seconds": primary["timeout_seconds"],
                }
            )
        cases.append(
            {
                "series": "frozen",
                "episodes": primary["frozen_control_episodes"],
                "horizon": primary["horizon"],
                "learning_enabled": False,
                "simulator": "basis",
                "shots": primary["shots"],
                "timeout_seconds": primary["timeout_seconds"],
            }
        )
    if args.group in ("aer", "all"):
        cases.append(
            {
                "series": "aer_cross_check",
                "learning_enabled": True,
                "simulator": "aer",
                **protocol["aer_cross_check"],
            }
        )
    for pilot in protocol["target_pilots"]:
        group = "noise" if pilot["noise"] else "target"
        if args.group in (group, "all"):
            cases.append(
                {
                    "series": "target_noise" if pilot["noise"] else "target_ideal",
                    "learning_enabled": True,
                    "simulator": "target",
                    "timeout_seconds": protocol["target_timeout_seconds"],
                    **pilot,
                }
            )

    for case in cases:
        if any(
            row["case"] == case and row["status"] == "completed"
            for row in report["conditions"]
        ):
            continue
        filename = (
            f"{case['series']}-e{case['episodes']}-h{case['horizon']}-"
            f"shots{case['shots']}.json"
        )
        output = args.output / filename
        command = [
            sys.executable,
            "-m",
            "qpu_rl.cartpole_cli",
            "--episodes",
            str(case["episodes"]),
            "--horizon",
            str(case["horizon"]),
            "--shots",
            str(case["shots"]),
            "--seed",
            str(primary["seed"]),
            "--output",
            str(output),
        ]
        if not case["learning_enabled"]:
            command.append("--freeze-learning")
        if case["simulator"] == "target":
            command.extend(["--target-name", protocol["target_name"]])
            command.append("--target-noise" if case["noise"] else "--target-ideal")
        else:
            command.extend(["--simulator", case["simulator"]])
        row: dict[str, Any] = {
            "case": case,
            "shots": case["shots"],
            "raw_file": str(output),
        }
        started = datetime.now(UTC)
        try:
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=case["timeout_seconds"],
                check=False,
            )
            if process.returncode:
                row.update(status="failed", error=process.stderr[-6000:])
            else:
                result = json.loads(output.read_text())
                row.update(status="completed", result=result)
                if case["series"] in ("learning", "frozen"):
                    settings = protocol["reference"]
                    reference = simulate_experiment(
                        case["episodes"],
                        shots=settings["shots"],
                        horizon=case["horizon"],
                        seed=settings["seed"],
                        learning_enabled=case["learning_enabled"],
                    )
                    row["reference"] = {
                        "shots": settings["shots"],
                        "seed": settings["seed"],
                        "summary": reference["summary"],
                        "role": "Independent validation after the circuit run.",
                    }
                print(
                    f"{case['series']} E={case['episodes']} H={case['horizon']}: "
                    f"return={result['summary']['mean_evaluation_return']:.4f}, "
                    f"survival={result['summary']['survived_horizon_fraction']:.4f}, "
                    f"seconds={result['execution_seconds']:.2f}",
                    flush=True,
                )
        except subprocess.TimeoutExpired:
            row.update(status="timeout", result=None)
        row["wall_seconds"] = (datetime.now(UTC) - started).total_seconds()
        if row["status"] != "completed":
            print(f"{case['series']} E={case['episodes']}: {row['status']}", flush=True)
        report["conditions"].append(row)
        _save(report, path)


if __name__ == "__main__":
    main()
