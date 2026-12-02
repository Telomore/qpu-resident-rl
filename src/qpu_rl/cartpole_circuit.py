"""Compose a complete resident finite-precision CartPole learning experiment."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit

from qpu_rl.cartpole_environment import append_transition, decode_state
from qpu_rl.cartpole_learner import (
    CartPoleLearnerWorkspace,
    append_policy,
    append_update,
)

QUBITS = 156
Q_VALUES = 32
Q_BITS = 3
STATE_BITS = 8
STEP_OUTPUT_BITS = 11


@dataclass(frozen=True)
class CartPoleExperiment:
    """Settings fixed before the single training/evaluation submission.

    ``training_start`` and ``evaluation_start`` optionally fix encoded states.
    Otherwise each episode starts from an on-device random central-grid state,
    with negative cart position for training and positive position for evaluation.
    """

    episodes: int = 8
    horizon: int = 6
    learning_enabled: bool = True
    training_start: int | None = None
    evaluation_start: int | None = None

    def __post_init__(self) -> None:
        for name, value, low, high in (
            ("episodes", self.episodes, 0, 64),
            ("horizon", self.horizon, 1, 7),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer.")
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}.")
        if type(self.learning_enabled) is not bool:
            raise TypeError("learning_enabled must be a bool.")
        for name in ("training_start", "evaluation_start"):
            value = getattr(self, name)
            if value is not None:
                if type(value) is not int:
                    raise TypeError(f"{name} must be an integer or None.")
                if not 0 <= value < 256:
                    raise ValueError(f"{name} must be between zero and 255.")

    @property
    def output_bits(self) -> int:
        """Return the passive evaluation log plus the final learned table width."""
        return STATE_BITS + STEP_OUTPUT_BITS * self.horizon + Q_VALUES * Q_BITS


def _prepare_start(
    circuit: QuantumCircuit,
    state: list[Qubit],
    coin: Qubit,
    *,
    training: bool,
    fixed: int | None,
) -> None:
    """Prepare a basis mixture; tracing each coin prevents coherent start aliases."""
    circuit.reset(state)
    if fixed is not None:
        for bit, qubit in enumerate(state):
            if fixed >> bit & 1:
                circuit.x(qubit)
        return
    circuit.x(state[0 if training else 1])
    for coordinate in range(1, 4):
        low, high = state[2 * coordinate : 2 * coordinate + 2]
        circuit.reset(coin)
        circuit.h(coin)
        circuit.x(low)
        circuit.cx(coin, low)
        circuit.cx(coin, high)
        circuit.reset(coin)


def build_cartpole_circuit(config: CartPoleExperiment) -> QuantumCircuit:
    """Build all learning episodes and held-out evaluation as device gates.

    Python unrolls only the predetermined schedule. It performs no runtime state
    transition, reward read, or Q update. All classical bits are terminal/passive
    outputs and never control this circuit.
    """
    q_table = QuantumRegister(Q_VALUES * Q_BITS, "cartpole_q")
    state_register = QuantumRegister(STATE_BITS, "cartpole_state")
    next_register = QuantumRegister(STATE_BITS, "cartpole_next")
    flags = QuantumRegister(4, "cartpole_flags")
    scratch = QuantumRegister(40, "cartpole_work")
    output = ClassicalRegister(config.output_bits, "out")
    circuit = QuantumCircuit(
        q_table, state_register, next_register, flags, scratch, output
    )
    state, next_state = list(state_register), list(next_register)
    done, next_done, action, reward = flags
    workspace = CartPoleLearnerWorkspace(tuple(scratch))
    observation = [state[index] for index in (1, 3, 5, 7)]
    next_observation = [next_state[index] for index in (1, 3, 5, 7)]

    def prepare_episode(*, training: bool) -> None:
        circuit.reset([*next_state, *flags, *scratch])
        _prepare_start(
            circuit,
            state,
            scratch[0],
            training=training,
            fixed=config.training_start if training else config.evaluation_start,
        )

    def step(*, training: bool, step_index: int) -> None:
        append_policy(
            circuit,
            q_table,
            observation,
            done,
            action,
            workspace,
            epsilon=0.5 if training else 0.0,
        )
        append_transition(
            circuit,
            state,
            done,
            action,
            next_state,
            next_done,
            reward,
            scratch,
        )
        if training:
            if step_index == config.horizon - 1:
                # This predetermined time limit terminates bootstrap targets.
                circuit.reset(next_done)
                circuit.x(next_done)
            append_update(
                circuit,
                q_table,
                observation,
                done,
                action,
                next_observation,
                next_done,
                reward,
                workspace,
                learning_enabled=config.learning_enabled,
            )
        else:
            offset = STATE_BITS + STEP_OUTPUT_BITS * step_index
            circuit.measure(
                [action, reward, next_done, *next_state],
                list(output)[offset : offset + STEP_OUTPUT_BITS],
            )
        # Discard overwritten data after updates/logging, preserving learned Q.
        circuit.reset(state)
        for current, following in zip(state, next_state, strict=True):
            circuit.swap(current, following)
        circuit.reset(done)
        circuit.swap(done, next_done)
        circuit.reset([action, reward])

    for _ in range(config.episodes):
        prepare_episode(training=True)
        for step_index in range(config.horizon):
            step(training=True, step_index=step_index)
    prepare_episode(training=False)
    circuit.measure(state, list(output)[:STATE_BITS])
    for step_index in range(config.horizon):
        step(training=False, step_index=step_index)
    circuit.measure(q_table, list(output)[-Q_VALUES * Q_BITS :])
    circuit.metadata = {
        "experiment": "resident finite-precision CartPole",
        "config": asdict(config),
        "logical_qubits": QUBITS,
        "learned_memory_qubits": Q_VALUES * Q_BITS,
        "environment_buffer_qubits": 2 * STATE_BITS,
        "action_reward_done_qubits": 4,
        "shared_workspace_qubits": 40,
        "host_training_feedback_calls": 0,
        "online_python_environment_steps": 0,
        "host_parameter_updates": 0,
        "schedule": "All episodes and steps unrolled before one submission.",
        "transition_implementation": "Precompiled finite CartPole gate oracle.",
        "evaluation": "Held-out initial positions; learning disabled.",
        "scope": "Coarse CartPole-like approximation, not CartPole-v1 solved.",
    }
    return circuit


def decode_cartpole_count(bits: str, config: CartPoleExperiment) -> dict[str, Any]:
    """Decode a complete passive evaluation trajectory and final Q table."""
    raw = bits.replace(" ", "")
    if len(raw) != config.output_bits or any(bit not in "01" for bit in raw):
        raise ValueError("Count key has an invalid output width or character.")
    value = int(raw, 2)
    initial_state = value & 255
    previous = initial_state
    trajectory = []
    for step_index in range(config.horizon):
        offset = STATE_BITS + STEP_OUTPUT_BITS * step_index
        action = value >> offset & 1
        reward = value >> (offset + 1) & 1
        done = value >> (offset + 2) & 1
        next_state = value >> (offset + 3) & 255
        trajectory.append(
            {
                "state": previous,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "physical_done": done,
            }
        )
        previous = next_state
    q_offset = STATE_BITS + STEP_OUTPUT_BITS * config.horizon
    q_values = tuple(value >> (q_offset + Q_BITS * entry) & 7 for entry in range(32))
    return {
        "initial_state": initial_state,
        "initial_physical_state": list(decode_state(initial_state)),
        "trajectory": trajectory,
        "return": sum(step["reward"] for step in trajectory),
        "survived_horizon": not trajectory[-1]["physical_done"],
        "q_values": q_values,
    }


def summarize_cartpole_counts(
    counts: dict[str, int], config: CartPoleExperiment
) -> dict[str, Any]:
    """Summarize independent learner shots with pointwise sampling uncertainty."""
    shots = sum(counts.values())
    if shots <= 0 or any(
        type(count) is not int or count <= 0 for count in counts.values()
    ):
        raise ValueError("Counts must contain positive integer shot frequencies.")
    return_counts: dict[str, int] = {}
    q_counts: dict[str, int] = {}
    start_counts: dict[str, int] = {}
    survived = 0
    score_sum = 0
    score_square_sum = 0
    nonzero_values = 0
    for bits, frequency in counts.items():
        decoded = decode_cartpole_count(bits, config)
        score = decoded["return"]
        return_counts[str(score)] = return_counts.get(str(score), 0) + frequency
        q_key = ",".join(map(str, decoded["q_values"]))
        q_counts[q_key] = q_counts.get(q_key, 0) + frequency
        start = str(decoded["initial_state"])
        start_counts[start] = start_counts.get(start, 0) + frequency
        score_sum += frequency * score
        score_square_sum += frequency * score**2
        survived += frequency * decoded["survived_horizon"]
        nonzero_values += frequency * sum(value != 0 for value in decoded["q_values"])
    mean = score_sum / shots
    variance = (
        max(0.0, (score_square_sum - shots * mean**2) / (shots - 1))
        if shots > 1
        else None
    )
    z_value = NormalDist().inv_cdf(0.975)
    interval = (
        [
            max(0.0, mean - z_value * (variance / shots) ** 0.5),
            min(config.horizon, mean + z_value * (variance / shots) ** 0.5),
        ]
        if variance is not None
        else None
    )
    return {
        "shots": shots,
        "mean_evaluation_return": mean,
        "return_units": "survived macro-steps, including failure step",
        "return_counts": return_counts,
        "mean_return_approximate_95_percent_interval": interval,
        "mean_return_95_percent_hoeffding_interval": [
            max(0.0, mean - config.horizon * math.sqrt(math.log(40) / (2 * shots))),
            min(
                config.horizon,
                mean + config.horizon * math.sqrt(math.log(40) / (2 * shots)),
            ),
        ],
        "interval_limitation": "Normal approximation; pointwise and finite-sample.",
        "survived_horizon_fraction": survived / shots,
        "mean_nonzero_q_entries": nonzero_values / shots,
        "initial_state_counts": start_counts,
        "q_counts": q_counts,
    }
