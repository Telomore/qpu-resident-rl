"""Compose the complete training and evaluation process into one circuit."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qpu_rl.environment import TaskSpec, append_transition
from qpu_rl.learner import LearnerWorkspace, append_policy, append_update


@dataclass(frozen=True)
class Experiment:
    """Configuration fixed before submission; no values change during a job."""

    episodes: int = 4
    quit_action: int = 0
    good_action: int = 1
    learning_enabled: bool = True
    bootstrap_enabled: bool = True
    memory_exposure: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.episodes, bool) or not isinstance(self.episodes, int):
            raise TypeError("episodes must be an integer.")
        if not 0 <= self.episodes <= 128:
            raise ValueError("episodes must be between 0 and 128.")
        TaskSpec(self.quit_action, self.good_action)

    @property
    def task(self) -> TaskSpec:
        """Return the immutable environment configuration."""
        return TaskSpec(self.quit_action, self.good_action)


def build_circuit(config: Experiment) -> QuantumCircuit:
    """Build a 19-qubit circuit with resident Q values and a final evaluation.

    The 18 output bits contain final Q (0:8), then each evaluation transition's
    action, next state, next done, and two reward bits (8:13 and 13:18).
    Passive measurements log evaluation only. No measurement controls training.
    Each shot starts from zero and trains an independent learner.
    """
    q_values = QuantumRegister(8, "q_values")
    environment = QuantumRegister(4, "environment")
    action = QuantumRegister(1, "action")
    reward = QuantumRegister(2, "reward")
    scratch = QuantumRegister(4, "scratch")
    output = ClassicalRegister(18, "out")
    circuit = QuantumCircuit(q_values, environment, action, reward, scratch, output)
    state, done, next_state, next_done = environment
    workspace = LearnerWorkspace.from_register(scratch)

    def append_step(*, training: bool, output_offset: int | None = None) -> None:
        append_policy(
            circuit,
            q_values,
            state,
            done,
            action[0],
            workspace,
            epsilon=0.5 if training else 0.0,
        )
        append_transition(
            circuit,
            state,
            done,
            action[0],
            next_state,
            next_done,
            reward,
            config.task,
        )
        if training:
            append_update(
                circuit,
                q_values,
                state,
                done,
                action[0],
                next_state,
                next_done,
                reward,
                workspace,
                learning_enabled=config.learning_enabled,
                bootstrap_enabled=config.bootstrap_enabled,
            )
        if output_offset is not None:
            circuit.measure(
                [action[0], next_state, next_done, *reward],
                list(output)[output_offset : output_offset + 5],
            )
        # Discard old state only after the transition and update consumed it.
        circuit.reset([state, done])
        circuit.swap(state, next_state)
        circuit.swap(done, next_done)
        circuit.reset([action[0], *reward])
        if config.memory_exposure:
            # The execution noise model gives each id an explicit, declared
            # memory exposure; this is a sensitivity scenario, not a scheduler.
            circuit.id(q_values)

    for _ in range(config.episodes):
        circuit.reset([state, done])
        for _ in range(2):
            append_step(training=True)
    circuit.reset([state, done])
    append_step(training=False, output_offset=8)
    append_step(training=False, output_offset=13)
    circuit.measure(q_values, list(output)[:8])
    circuit.metadata = {
        "experiment": asdict(config),
        "host_training_feedback_calls": 0,
        "interpretation": "Each shot is a complete independent training run.",
    }
    return circuit
