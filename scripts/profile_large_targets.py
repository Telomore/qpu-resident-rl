"""Compile selected large-system circuits against the bundled IBM target."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CASES = ((8, 4), (16, 8), (32, 8), (64, 8))
DEFAULT_SEED = 1729
TARGET_CAPACITY = 133


def _worker(
    system_qubits: int, episodes: int, seed: int, policy_bits: int
) -> dict[str, Any]:
    """Build and profile one case inside its bounded child process."""
    from qpu_rl.large_circuit import LargeExperiment, build_large_circuit
    from qpu_rl.large_execution import profile_large_target

    config = LargeExperiment(
        system_qubits=system_qubits,
        episodes=episodes,
        policy_bits=policy_bits,
    )
    start = time.perf_counter()
    circuit = build_large_circuit(config)
    build_seconds = time.perf_counter() - start
    target_report = profile_large_target(circuit, seed=seed)
    return {
        "system_qubits": system_qubits,
        "episodes": episodes,
        "policy_bits": policy_bits,
        "seed_transpiler": seed,
        "required_circuit_qubits": circuit.num_qubits,
        "circuit_build_seconds": build_seconds,
        "status": target_report["status"],
        "target_profile": target_report,
    }


def _atomic_write(destination: Path, document: dict[str, Any]) -> None:
    """Replace the report as a complete JSON document."""
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n")
    temporary.replace(destination)


def _run_profiles(
    output: Path, timeout: int, seed: int, *, append_compact_64: bool = False
) -> None:
    """Run each compile separately and save every completed result promptly."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if append_compact_64 and output.exists():
        document = json.loads(output.read_text())
        document["timeout_seconds_per_case"] = timeout
    else:
        document = {
            "scope": (
                "Offline compilation to the bundled FakeTorino snapshot. "
                "No live hardware or IBM account was queried."
            ),
            "target": "FakeTorino",
            "target_capacity_qubits": TARGET_CAPACITY,
            "seed_transpiler": seed,
            "timeout_seconds_per_case": timeout,
            "cases": [],
        }
    cases = ((64, 8, 1),) if append_compact_64 else tuple((n, k, 2) for n, k in CASES)
    _atomic_write(output, document)

    script = Path(__file__).resolve()
    for system_qubits, episodes, policy_bits in cases:
        existing = next(
            (
                row
                for row in document["cases"]
                if row.get("system_qubits") == system_qubits
                and row.get("episodes") == episodes
                and row.get("policy_bits", 2) == policy_bits
            ),
            None,
        )
        if existing is not None:
            print(
                f"N={system_qubits} K={episodes} policy_bits={policy_bits}: "
                "already present; keeping saved profile",
                flush=True,
            )
            continue
        command = [
            sys.executable,
            str(script),
            "--worker",
            str(system_qubits),
            str(episodes),
            "--seed",
            str(seed),
            "--policy-bits",
            str(policy_bits),
        ]
        row: dict[str, Any] = {
            "system_qubits": system_qubits,
            "episodes": episodes,
            "policy_bits": policy_bits,
            "required_circuit_qubits": (
                system_qubits * 2 if policy_bits == 1 else 3 * system_qubits + 1
            ),
            "available_target_qubits": TARGET_CAPACITY,
            "seed_transpiler": seed,
            "timeout_seconds": timeout,
        }
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
            )
            if completed.returncode:
                row.update(
                    status="failed",
                    error=completed.stderr[-4000:],
                    stdout_tail=completed.stdout[-1000:],
                )
            else:
                profile = json.loads(completed.stdout)
                row.update(profile)
                report = profile["target_profile"]
                resources = report.get("resources", {})
                row["instruction_compatible"] = report.get(
                    "instruction_compatible", False
                )
                row["native_gates"] = resources.get("operations")
                row["active_physical_qubits"] = resources.get("active_qubits")
                row["duration_lower_bound_seconds"] = report.get(
                    "duration_lower_bound_seconds"
                )
                row["historical_snapshot"] = report.get("snapshot_last_update")
                row["snapshot_properties_sha256"] = report.get(
                    "snapshot_properties_sha256"
                )
                print(
                    f"N={system_qubits} K={episodes} "
                    f"policy_bits={policy_bits}: {row['status']} "
                    f"width={row['required_circuit_qubits']} "
                    f"active={row['active_physical_qubits']} "
                    f"seconds={row.get('duration_lower_bound_seconds')}",
                    flush=True,
                )
        except subprocess.TimeoutExpired as error:
            row["status"] = "timeout"
            row["timeout_note"] = (
                "The per-case child process exceeded its limit. No partial "
                "target-compile result is treated as complete."
            )
            if error.stderr:
                row["stderr_tail"] = str(error.stderr)[-2000:]
            print(f"N={system_qubits} K={episodes}: timeout", flush=True)
        except (json.JSONDecodeError, KeyError) as error:
            row.update(status="failed", error=f"Invalid worker output: {error}")
            print(f"N={system_qubits} K={episodes}: failed ({error})", flush=True)

        document["cases"].append(row)
        _atomic_write(output, document)


def main() -> None:
    """Run target profiles or execute one hidden child-process case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/large_scaling/target-profiles.json"),
    )
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--worker", nargs=2, type=int, metavar=("SYSTEM_QUBITS", "EPISODES")
    )
    parser.add_argument("--policy-bits", type=int, default=2)
    parser.add_argument(
        "--append-compact-64",
        action="store_true",
        help="append an N=64, K=8, one-bit policy profile to the saved report",
    )
    args = parser.parse_args()

    if args.worker:
        profile = _worker(*args.worker, args.seed, args.policy_bits)
        print(json.dumps(profile, separators=(",", ":")))
        return
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    _run_profiles(
        args.output,
        args.timeout,
        args.seed,
        append_compact_64=args.append_compact_64,
    )


if __name__ == "__main__":
    main()
