"""Command-line execution of the many-qubit quantum-control environment."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from qpu_rl.execution import execute_backend, versions
from qpu_rl.ibm_targets import max_system_qubits, resolve_snapshot, target_metadata
from qpu_rl.large_circuit import (
    LargeExperiment,
    build_large_circuit,
    summarize_large_counts,
)
from qpu_rl.large_execution import execute_large_simulator, profile_large_target


def main() -> None:
    """Run one full many-qubit calibration and state-preparation experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-qubits", type=int)
    parser.add_argument("--target-name", default="largest", help="Offline IBM snapshot")
    parser.add_argument(
        "--fit-target",
        action="store_true",
        help="Fit both environment and learned memory in the selected target",
    )
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--policy-bits", type=int, choices=[1, 2], default=2)
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--freeze-learning", action="store_true")
    parser.add_argument("--invert-reward", action="store_true")
    parser.add_argument("--phase-flip", action="store_true")
    parser.add_argument("--profile-ibm", action="store_true")
    parser.add_argument(
        "--target-ideal",
        action="store_true",
        help="Simulate the IBM-target-compiled circuit without hardware noise",
    )
    parser.add_argument("--backend-name", help="Submit a real job to this IBM backend")
    parser.add_argument("--output", type=Path, default=Path("results/large/demo.json"))
    args = parser.parse_args()
    if args.target_ideal and args.backend_name:
        parser.error("--target-ideal cannot be combined with a live backend")
    if args.fit_target and args.system_qubits is not None:
        parser.error("Choose --fit-target or --system-qubits, not both")
    if args.fit_target and args.backend_name:
        parser.error(
            "For live execution, specify system size after checking that backend"
        )
    try:
        snapshot = resolve_snapshot(args.target_name)
    except ValueError as error:
        parser.error(str(error))
    system_qubits = (
        max_system_qubits(snapshot.num_qubits, args.policy_bits)
        if args.fit_target
        else (16 if args.system_qubits is None else args.system_qubits)
    )
    config = LargeExperiment(
        system_qubits=system_qubits,
        episodes=args.episodes,
        learning_enabled=not args.freeze_learning,
        invert_reward=args.invert_reward,
        phase_flip=args.phase_flip,
        policy_bits=args.policy_bits,
    )
    circuit = build_large_circuit(config)
    if args.target_ideal:
        from qpu_rl.target_validation import execute_target_simulator

        if config.total_qubits > snapshot.num_qubits:
            parser.error("The circuit exceeds the selected snapshot capacity")
        result = execute_target_simulator(
            circuit,
            shots=args.shots,
            seed=args.seed,
            noisy=False,
            snapshot_name=args.target_name,
        )
    elif args.backend_name:
        from qiskit_ibm_runtime import QiskitRuntimeService

        backend = QiskitRuntimeService().backend(args.backend_name)
        result = execute_backend(circuit, backend, shots=args.shots, seed=args.seed)
    else:
        result = execute_large_simulator(circuit, shots=args.shots, seed=args.seed)
    result["config"] = asdict(config)
    result.setdefault("host_training_feedback_calls", 0)
    result.setdefault("versions", versions())
    result["summary"] = summarize_large_counts(result["counts"], config)
    result["boundary"] = circuit.metadata
    result["target_assumption"] = target_metadata(snapshot)
    result["target_fitted"] = args.fit_target
    if args.profile_ibm:
        result["ibm_target"] = profile_large_target(
            circuit, seed=args.seed, snapshot_name=args.target_name
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
