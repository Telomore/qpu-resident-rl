"""Run declared noise sensitivities with a wall-time budget per condition."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Archive successful results and explicit timeouts without postselection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, default=Path("results/noise"))
    parser.add_argument("--skip-full", action="store_true")
    parser.add_argument("--backend", choices=["aer", "fake-torino"], default="aer")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = [] if args.skip_full else [("full", 0, 0)]
    if args.backend == "aer":
        cases.extend(
            ("memory", k, delay) for k, delay in [(0, 0), (4, 0), (16, 0), (16, 1)]
        )
    else:
        cases = [("full", 0, 0), ("full", 4, 0)]
    report = {
        "scope": "Simulated sensitivity; memory profile omits gate depolarization.",
        "shots_per_condition": args.shots,
        "timeout_seconds": args.timeout,
        "conditions": [],
    }
    for profile, episodes, delay in cases:
        destination = args.output / f"{profile}-k{episodes}-delay{delay}.json"
        command = [
            sys.executable,
            "-m",
            "qpu_rl",
            "--noise",
            "--noise-profile",
            profile,
            "--backend",
            args.backend,
            "--episodes",
            str(episodes),
            "--shots",
            str(args.shots),
            "--memory-delay-us",
            str(delay),
            "--output",
            str(destination),
        ]
        row = {"profile": profile, "episodes": episodes, "memory_delay_us": delay}
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
            row["status"] = "completed" if completed.returncode == 0 else "failed"
            if completed.returncode == 0:
                row["result"] = json.loads(destination.read_text())
                print(
                    f"{profile} K={episodes} delay={delay}: "
                    f"{row['result']['summary']['mean_return']:.4f}",
                    flush=True,
                )
            else:
                row["error"] = completed.stderr[-4000:]
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"
            print(f"{profile} K={episodes} delay={delay}: timeout", flush=True)
        report["conditions"].append(row)
        (args.output / "assessment.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        if args.backend == "fake-torino" and row["status"] != "completed":
            report["conditions"].append(
                {
                    "profile": "full",
                    "episodes": 4,
                    "status": "not_run",
                    "reason": "Baseline condition did not complete within the budget.",
                }
            )
            (args.output / "assessment.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            break


if __name__ == "__main__":
    main()
