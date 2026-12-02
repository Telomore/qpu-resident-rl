"""Run a separate CartPole experiment with all training encoded in one circuit."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from qpu_rl import __version__
from qpu_rl.cartpole_circuit import (
    CartPoleExperiment,
    build_cartpole_circuit,
    decode_cartpole_count,
    summarize_cartpole_counts,
)
from qpu_rl.cartpole_environment import model_spec
from qpu_rl.execution import versions
from qpu_rl.large_execution import execute_large_simulator, profile_large_target
from qpu_rl.target_validation import execute_target_simulator


def main() -> None:
    """Submit one complete learner circuit and inspect only final results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--shots", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--simulator",
        choices=["basis", "aer"],
        default="basis",
        help="Execute the same circuit with audited basis trajectories or Aer MPS",
    )
    parser.add_argument("--freeze-learning", action="store_true")
    parser.add_argument("--training-start", type=int)
    parser.add_argument("--evaluation-start", type=int)
    parser.add_argument("--profile-ibm", action="store_true")
    parser.add_argument("--target-name", default="largest")
    target_mode = parser.add_mutually_exclusive_group()
    target_mode.add_argument("--target-ideal", action="store_true")
    target_mode.add_argument("--target-noise", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("results/cartpole/demo.json")
    )
    args = parser.parse_args()
    try:
        config = CartPoleExperiment(
            episodes=args.episodes,
            horizon=args.horizon,
            learning_enabled=not args.freeze_learning,
            training_start=args.training_start,
            evaluation_start=args.evaluation_start,
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    circuit = build_cartpole_circuit(config)
    if args.target_ideal or args.target_noise:
        result = execute_target_simulator(
            circuit,
            shots=args.shots,
            seed=args.seed,
            noisy=args.target_noise,
            snapshot_name=args.target_name,
        )
    elif args.simulator == "aer":
        result = execute_large_simulator(circuit, shots=args.shots, seed=args.seed)
    else:
        from qpu_rl.basis_simulator import execute_basis_simulator

        result = execute_basis_simulator(circuit, shots=args.shots, seed=args.seed)
    # No result is available above this point until all training/evaluation ends.
    result["project_version"] = __version__
    result["versions"] = versions()
    result["config"] = asdict(config)
    result["model"] = model_spec()
    result["boundary"] = circuit.metadata
    result.setdefault("host_training_feedback_calls", 0)
    result["summary"] = summarize_cartpole_counts(result["counts"], config)
    from qpu_rl.cartpole_reference import encode_state, observation, transition

    agreeing = 0
    policy_agreeing = 0
    for bits, count in result["counts"].items():
        decoded = decode_cartpole_count(bits, config)
        done = 0
        valid = True
        policy_valid = True
        q_values = decoded["q_values"]
        for step in decoded["trajectory"]:
            reference_state = tuple((step["state"] >> (2 * i)) & 3 for i in range(4))
            expected_state, expected_done, expected_reward = transition(
                reference_state, bool(done), step["action"]
            )
            expected = encode_state(expected_state), int(expected_done), expected_reward
            actual = step["next_state"], step["physical_done"], step["reward"]
            valid = valid and expected == actual
            address = observation(reference_state)
            pair = q_values[2 * address : 2 * address + 2]
            policy_valid = policy_valid and (
                step["action"] == 0 if done else pair[step["action"]] == max(pair)
            )
            done = step["physical_done"]
        agreeing += count * valid
        policy_agreeing += count * policy_valid
    shots = result["summary"]["shots"]
    result["post_execution_checks"] = {
        "independent_trajectory_agreement": agreeing / shots,
        "evaluation_policy_agreement": policy_agreeing / shots,
        "role": "Read-only analysis after execution; no feedback to the circuit.",
    }
    result["source_sha256_at_run"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [
            *sorted(Path("src/qpu_rl").glob("cartpole_*.py")),
            Path("src/qpu_rl/basis_simulator.py"),
            Path("uv.lock"),
        ]
    }
    if args.profile_ibm:
        result["ibm_target"] = profile_large_target(
            circuit, seed=args.seed, snapshot_name=args.target_name
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "summary": {
                    key: value
                    for key, value in result["summary"].items()
                    if key != "q_counts"
                },
                "checks": result["post_execution_checks"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
