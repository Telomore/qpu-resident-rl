"""Bound a full resident CartPole target compilation and retain its outcome."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from qpu_rl.cartpole_circuit import CartPoleExperiment, build_cartpole_circuit
from qpu_rl.large_execution import profile_large_target


def main() -> None:
    """Profile the complete trained circuit without submitting a hardware job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--target-name", default="largest")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--output", type=Path, default=Path("results/cartpole_target/full-profile.json")
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.worker:
        circuit = build_cartpole_circuit(
            CartPoleExperiment(args.episodes, args.horizon)
        )
        report = profile_large_target(circuit, snapshot_name=args.target_name)
        args.output.write_text(
            json.dumps({"status": "completed", "profile": report}, indent=2) + "\n"
        )
        return
    command = [
        sys.executable,
        __file__,
        "--worker",
        "--episodes",
        str(args.episodes),
        "--horizon",
        str(args.horizon),
        "--target-name",
        args.target_name,
        "--output",
        str(args.output),
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=args.timeout, check=False
        )
        if completed.returncode:
            report = {"status": "failed", "error": completed.stderr[-5000:]}
        else:
            report = json.loads(args.output.read_text())
    except subprocess.TimeoutExpired:
        report = {"status": "timeout", "profile": None}
    report.update(
        episodes=args.episodes,
        horizon=args.horizon,
        timeout_seconds=args.timeout,
        hardware_jobs_submitted=0,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Full CartPole native compilation: {report['status']}", flush=True)


if __name__ == "__main__":
    main()
