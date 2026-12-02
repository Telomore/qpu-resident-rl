"""Resident local control learning and global many-qubit GHZ verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import Any

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qpu_rl.confidence_policy import append_confidence_update, append_switch_update
from qpu_rl.quantum_environment import (
    append_bell_probe,
    append_ghz_candidate,
    append_ghz_verifier,
)


@dataclass(frozen=True)
class LargeExperiment:
    """Fixed settings for local calibration and a global target-state test."""

    system_qubits: int = 16
    episodes: int = 8
    good_actions: tuple[int, ...] | None = None
    learning_enabled: bool = True
    invert_reward: bool = False
    phase_flip: bool = False
    policy_bits: int = 2

    def __post_init__(self) -> None:
        for name, value in (
            ("system_qubits", self.system_qubits),
            ("episodes", self.episodes),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
        if not 2 <= self.system_qubits <= 256:
            raise ValueError("system_qubits must be between 2 and 256.")
        if not 0 <= self.episodes <= 64:
            raise ValueError("episodes must be between 0 and 64.")
        if type(self.policy_bits) is not int or self.policy_bits not in (1, 2):
            raise ValueError("policy_bits must be 1 or 2.")
        if self.good_actions is not None:
            labels = tuple(self.good_actions)
            if len(labels) != self.system_qubits - 1:
                raise ValueError("One good action is required for every edge.")
            if any(type(value) is not int or value not in (0, 1) for value in labels):
                raise ValueError("Good actions must be integer bits.")
            object.__setattr__(self, "good_actions", labels)
        for name in ("learning_enabled", "invert_reward", "phase_flip"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")

    @property
    def labels(self) -> tuple[int, ...]:
        """Return the fixed environment mapping, never given to the learner."""
        if self.good_actions is not None:
            return self.good_actions
        return tuple((edge + 1) % 2 for edge in range(self.system_qubits - 1))

    @property
    def total_qubits(self) -> int:
        """Count environment, learned memory, and shared workspace qubits."""
        work = 3 if self.policy_bits == 2 else 1
        return self.system_qubits + self.policy_bits * (self.system_qubits - 1) + work


def build_large_circuit(config: LargeExperiment) -> QuantumCircuit:
    """Build the full training run followed by a destructive global fidelity test.

    No training measurement is sent to the host. The first N output bits encode
    the globally decoded system. Remaining bits encode learned confidence cells.
    The all-zero system probability equals the candidate's GHZ target fidelity.
    """
    count = config.system_qubits
    system = QuantumRegister(count, "system")
    memory = QuantumRegister(config.policy_bits * (count - 1), "policy")
    workspace = QuantumRegister(2, "update_work") if config.policy_bits == 2 else None
    reward = QuantumRegister(1, "reward")
    output = ClassicalRegister(count + len(memory), "out")
    registers = [system, memory]
    if workspace is not None:
        registers.append(workspace)
    circuit = QuantumCircuit(*registers, reward, output)
    if config.policy_bits == 2:
        for edge in range(count - 1):
            circuit.x(memory[2 * edge])
    action_bits = [
        memory[config.policy_bits * edge + config.policy_bits - 1]
        for edge in range(count - 1)
    ]
    for _ in range(config.episodes):
        for edge, good_action in enumerate(config.labels):
            left, right = system[edge], system[edge + 1]
            circuit.reset([left, right, reward[0]])
            append_bell_probe(
                circuit, left, right, action_bits[edge], reward[0], good_action
            )
            if config.policy_bits == 2:
                append_confidence_update(
                    circuit,
                    memory[2 * edge : 2 * edge + 2],
                    reward[0],
                    workspace,
                    learning_enabled=config.learning_enabled,
                    invert_reward=config.invert_reward,
                )
            else:
                append_switch_update(
                    circuit,
                    memory[edge],
                    reward[0],
                    learning_enabled=config.learning_enabled,
                    invert_reward=config.invert_reward,
                )
            circuit.reset([left, right, reward[0]])
    circuit.reset(system)
    append_ghz_candidate(circuit, system, action_bits, config.labels)
    if config.phase_flip:
        circuit.z(system[0])
    append_ghz_verifier(circuit, system)
    circuit.measure(system, list(output)[:count])
    circuit.measure(memory, list(output)[count:])
    circuit.metadata = {
        "experiment": asdict(config),
        "system_qubits": count,
        "learned_memory_qubits": len(memory),
        "shared_workspace_qubits": 3 if config.policy_bits == 2 else 1,
        "policy_bits_per_edge": config.policy_bits,
        "host_training_feedback_calls": 0,
        "training_task": "local Bell-probe entangler calibration",
        "evaluation_task": "global GHZ fidelity via inverse target preparation",
        "interpretation": "Each shot is an independent complete learning run.",
    }
    return circuit


def wilson_interval(successes: int, shots: int) -> list[float]:
    """Return a 95% Wilson interval for a binary measured target projection."""
    z_value = NormalDist().inv_cdf(0.975)
    frequency = successes / shots
    denominator = 1 + z_value**2 / shots
    center = (frequency + z_value**2 / (2 * shots)) / denominator
    half_width = (
        z_value
        * (frequency * (1 - frequency) / shots + z_value**2 / (4 * shots**2)) ** 0.5
        / denominator
    )
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


def summarize_large_counts(
    counts: dict[str, int], config: LargeExperiment
) -> dict[str, Any]:
    """Decode measured fidelity and independently inspect learned local policies.

    Policy-implied fidelity is an ideal-model diagnostic. It is not a substitute
    for the physical target-projection measurement under noise.
    """
    shots = sum(counts.values())
    if shots <= 0:
        raise ValueError("At least one shot is required.")
    contexts = config.system_qubits - 1
    state_count = 2**config.policy_bits
    memory_counts = [[0] * state_count for _ in range(contexts)]
    success = 0
    all_correct = 0
    for bits, frequency in counts.items():
        value = int(bits.replace(" ", ""), 2)
        success += frequency * (value & ((1 << config.system_qubits) - 1) == 0)
        scores = [
            (value >> (config.system_qubits + config.policy_bits * edge))
            & (state_count - 1)
            for edge in range(contexts)
        ]
        for edge, score in enumerate(scores):
            memory_counts[edge][score] += frequency
        all_correct += frequency * all(
            (score >> (config.policy_bits - 1)) == label
            for score, label in zip(scores, config.labels, strict=True)
        )
    correct = [
        sum(
            row[score]
            for score in range(state_count)
            if score >> (config.policy_bits - 1) == config.labels[edge]
        )
        / shots
        for edge, row in enumerate(memory_counts)
    ]
    correct_all_probability = all_correct / shots
    ideal_implied = (
        0.25 * (1 - correct_all_probability)
        if config.phase_flip
        else 0.25 + 0.75 * correct_all_probability
    )
    return {
        "shots": shots,
        "policy_bits_per_edge": config.policy_bits,
        "observed_ghz_fidelity": success / shots,
        "fidelity_wilson_95_percent_interval": wilson_interval(success, shots),
        "global_target_projection_successes": success,
        "mean_correct_edge_policy_fraction": sum(correct) / contexts,
        "all_edge_policies_correct_fraction": correct_all_probability,
        "ideal_fidelity_implied_by_measured_policy": ideal_implied,
        "edge_correct_policy_fractions": correct,
        "confidence_state_counts": memory_counts,
    }
