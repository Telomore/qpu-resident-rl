"""Command-line entry point for reproducible simulator experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qpu_rl.circuit import Experiment, build_circuit
from qpu_rl.execution import (
    NoiseSettings,
    execute_backend,
    execute_simulator,
    profile_ibm_target,
    summarize_counts,
)


def main() -> None:
    """Execute one declared experiment and write its complete provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--quit-action", type=int, choices=[0, 1], default=0)
    parser.add_argument("--good-action", type=int, choices=[0, 1], default=1)
    parser.add_argument("--freeze-learning", action="store_true")
    parser.add_argument("--disable-bootstrap", action="store_true")
    parser.add_argument("--noise", action="store_true")
    parser.add_argument(
        "--noise-profile",
        choices=["full", "memory"],
        default="full",
        help=(
            "memory omits gate depolarization; retains reset/readout "
            "and optional memory exposure"
        ),
    )
    parser.add_argument(
        "--backend", choices=["aer", "fake-torino", "ibm"], default="aer"
    )
    parser.add_argument("--backend-name", help="Live IBM name for --backend ibm")
    parser.add_argument("--memory-delay-us", type=float, default=0.0)
    parser.add_argument("--profile-ibm", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/experiment.json"))
    args = parser.parse_args()
    if args.memory_delay_us and not args.noise:
        parser.error("--memory-delay-us requires --noise")
    if args.backend == "ibm" and not args.backend_name:
        parser.error("--backend ibm requires --backend-name")
    if args.backend != "aer" and args.memory_delay_us:
        parser.error("Memory sensitivity is supported only with --backend aer")
    if args.backend != "aer" and args.noise_profile != "full":
        parser.error("--noise-profile applies only to --backend aer")
    if args.backend == "ibm" and args.noise:
        parser.error("--noise configures simulation and cannot be used with ibm")
    config = Experiment(
        episodes=args.episodes,
        quit_action=args.quit_action,
        good_action=args.good_action,
        learning_enabled=not args.freeze_learning,
        bootstrap_enabled=not args.disable_bootstrap,
        memory_exposure=args.memory_delay_us > 0,
    )
    circuit = build_circuit(config)
    if args.backend == "aer":
        result = execute_simulator(
            circuit,
            shots=args.shots,
            seed=args.seed,
            noise=NoiseSettings(
                memory_delay_us=args.memory_delay_us,
                one_qubit_error=0.0 if args.noise_profile == "memory" else 0.0002,
                two_qubit_error=0.0 if args.noise_profile == "memory" else 0.002,
            )
            if args.noise
            else None,
        )
    elif args.backend == "fake-torino":
        from qpu_rl.target_validation import execute_target_simulator

        result = execute_target_simulator(
            circuit, shots=args.shots, seed=args.seed, noisy=args.noise
        )
    else:
        from qiskit_ibm_runtime import QiskitRuntimeService

        backend = QiskitRuntimeService().backend(args.backend_name)
        result = execute_backend(circuit, backend, shots=args.shots, seed=args.seed)
    result["config"] = circuit.metadata["experiment"]
    result["summary"] = summarize_counts(result["counts"], config.task)
    if args.profile_ibm:
        _, result["ibm_target"] = profile_ibm_target(circuit, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
