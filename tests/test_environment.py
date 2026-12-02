"""Truth-table and validation tests for the in-circuit environment."""

from itertools import product

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from qpu_rl.environment import TaskSpec, append_transition, transition


def _expected_transition(
    state: int, done: int, action: int, task: TaskSpec
) -> tuple[int, int, int]:
    """Return the frozen contract result without calling package logic."""
    if done == 1:
        return state, 1, 0
    if state == 0 and action == task.quit_action:
        return 0, 1, 1
    if state == 0:
        return 1, 0, 0
    if action == task.good_action:
        return 1, 1, 3
    return 1, 1, 0


def test_transition_matches_contract_exhaustively() -> None:
    """Check all task labels and input-bit combinations against the table."""
    for quit_action, good_action, state, done, action in product((0, 1), repeat=5):
        task = TaskSpec(quit_action=quit_action, good_action=good_action)
        assert transition(state, done, action, task) == _expected_transition(
            state, done, action, task
        )


def test_append_transition_exhaustive_aer() -> None:
    """Check every basis transition and verify that all inputs are preserved."""
    simulator = AerSimulator()
    circuits: list[QuantumCircuit] = []
    expected_values: list[int] = []

    for quit_action, good_action, state, done, action in product((0, 1), repeat=5):
        task = TaskSpec(quit_action=quit_action, good_action=good_action)
        next_state, next_done, reward = _expected_transition(state, done, action, task)

        circuit = QuantumCircuit(7, 7)
        for value, qubit in ((state, 0), (done, 1), (action, 2)):
            if value:
                circuit.x(qubit)
        append_transition(
            circuit,
            state=0,
            done=1,
            action=2,
            next_state=3,
            next_done=4,
            reward=(5, 6),
            task=task,
        )
        circuit.measure(range(7), range(7))
        circuits.append(circuit)

        expected_values.append(
            state
            | (done << 1)
            | (action << 2)
            | (next_state << 3)
            | (next_done << 4)
            | ((reward & 1) << 5)
            | (((reward >> 1) & 1) << 6)
        )

    compiled = transpile(
        circuits,
        backend=simulator,
        optimization_level=0,
        seed_transpiler=1927,
    )
    result = simulator.run(compiled, shots=1, seed_simulator=1927).result()

    for index, expected in enumerate(expected_values):
        counts = result.get_counts(index)
        assert len(counts) == 1
        bitstring = next(iter(counts)).replace(" ", "")
        assert int(bitstring, 2) == expected


@pytest.mark.parametrize(
    ("quit_action", "good_action"),
    [(0, 1), (1, 0)],
)
def test_task_spec_is_immutable(quit_action: int, good_action: int) -> None:
    """Task labels cannot change after circuit construction."""
    task = TaskSpec(quit_action=quit_action, good_action=good_action)
    with pytest.raises(AttributeError):
        task.quit_action = good_action  # type: ignore[misc]


@pytest.mark.parametrize("field", ["quit_action", "good_action"])
@pytest.mark.parametrize("value", [-1, 2, True, "1"])
def test_task_spec_rejects_non_binary_integer_labels(field: str, value: object) -> None:
    """Task action labels must be integer bits, not merely truthy values."""
    with pytest.raises(ValueError, match=field):
        TaskSpec(**{field: value})


@pytest.mark.parametrize(
    ("state", "done", "action"),
    [(-1, 0, 0), (2, 0, 0), (0, -1, 0), (0, 2, 0), (0, 0, -1), (0, 0, 2)],
)
def test_transition_rejects_non_binary_inputs(
    state: int, done: int, action: int
) -> None:
    """The pure transition interface rejects values outside the bit domain."""
    with pytest.raises(ValueError):
        transition(state, done, action, TaskSpec())


def test_append_transition_requires_two_reward_qubits() -> None:
    """Reward outputs have exactly two bits in least-significant-first order."""
    circuit = QuantumCircuit(5)
    with pytest.raises(ValueError, match="two qubit references"):
        append_transition(circuit, 0, 1, 2, 3, 4, (5,), TaskSpec())
