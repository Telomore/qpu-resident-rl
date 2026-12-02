"""Basis-state and probability tests for the CartPole Q learner."""

from __future__ import annotations

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from qpu_rl.cartpole_learner import (
    QUBIT_COUNT,
    WORKSPACE_QUBITS,
    CartPoleLearnerWorkspace,
    _append_compare_three_bit_values,
    append_policy,
    append_update,
)


def _encode_table(values: tuple[int, ...]) -> int:
    return sum(value << (3 * index) for index, value in enumerate(values))


def _set_bits(circuit: QuantumCircuit, register: QuantumRegister, value: int) -> None:
    for index, qubit in enumerate(register):
        if (value >> index) & 1:
            circuit.x(qubit)


def _update_circuit(
    values: tuple[int, ...],
    state_value: int,
    done_value: int,
    action_value: int,
    next_state_value: int,
    next_done_value: int,
    reward_value: int,
    *,
    learning_enabled: bool = True,
) -> QuantumCircuit:
    q_values = QuantumRegister(QUBIT_COUNT, "q")
    state = QuantumRegister(4, "state")
    done = QuantumRegister(1, "done")
    action = QuantumRegister(1, "action")
    next_state = QuantumRegister(4, "next_state")
    next_done = QuantumRegister(1, "next_done")
    reward = QuantumRegister(1, "reward")
    work = QuantumRegister(WORKSPACE_QUBITS, "work")
    circuit = QuantumCircuit(
        q_values, state, done, action, next_state, next_done, reward, work
    )
    _set_bits(circuit, q_values, _encode_table(values))
    _set_bits(circuit, state, state_value)
    _set_bits(circuit, done, done_value)
    _set_bits(circuit, action, action_value)
    _set_bits(circuit, next_state, next_state_value)
    _set_bits(circuit, next_done, next_done_value)
    _set_bits(circuit, reward, reward_value)
    append_update(
        circuit,
        q_values,
        state,
        done[0],
        action[0],
        next_state,
        next_done[0],
        reward[0],
        CartPoleLearnerWorkspace.from_register(work),
        learning_enabled=learning_enabled,
    )
    q_out = ClassicalRegister(QUBIT_COUNT, "q_out")
    work_out = ClassicalRegister(WORKSPACE_QUBITS, "work_out")
    inputs_out = ClassicalRegister(12, "inputs_out")
    circuit.add_register(q_out, work_out, inputs_out)
    circuit.measure(q_values, q_out)
    circuit.measure(work, work_out)
    circuit.measure(state, inputs_out[0:4])
    circuit.measure(done, inputs_out[4])
    circuit.measure(action, inputs_out[5])
    circuit.measure(next_state, inputs_out[6:10])
    circuit.measure(next_done, inputs_out[10])
    circuit.measure(reward, inputs_out[11])
    return circuit


def _run(circuit: QuantumCircuit, shots: int = 1) -> dict[str, int]:
    simulator = AerSimulator(method="matrix_product_state")
    compiled = transpile(circuit, optimization_level=0)
    counts = (
        simulator.run(compiled, shots=shots, seed_simulator=311).result().get_counts()
    )
    return counts


def _decoded_counts(counts: dict[str, int]) -> list[tuple[int, int, int]]:
    """Return Q table, workspace, and preserved input values per outcome."""
    decoded: list[tuple[int, int, int]] = []
    for bitstring, count in counts.items():
        fields = bitstring.split()
        decoded.extend(
            (int(fields[-1], 2), int(fields[-2], 2), int(fields[-3], 2))
            for _ in range(count)
        )
    return decoded


def _expected_update(
    values: tuple[int, ...],
    state_value: int,
    done_value: int,
    action_value: int,
    next_state_value: int,
    next_done_value: int,
    reward_value: int,
    *,
    learning_enabled: bool = True,
) -> tuple[int, ...]:
    if done_value or not learning_enabled:
        return values
    if next_done_value:
        target = reward_value
    else:
        target = min(
            7,
            reward_value
            + max(values[2 * next_state_value], values[2 * next_state_value + 1]),
        )
    result = list(values)
    result[2 * state_value + action_value] = target
    return tuple(result)


@pytest.mark.parametrize(
    ("state", "action", "next_state", "next_done", "reward", "q_zero", "q_one"),
    [
        (9, 1, 3, 0, 1, 7, 0),
        (5, 0, 12, 1, 1, 4, 3),
        (7, 1, 7, 0, 1, 6, 1),
        (2, 1, 14, 0, 0, 2, 5),
        (15, 0, 8, 0, 1, 2, 6),
    ],
)
def test_update_writes_only_selected_cell_and_preserves_inputs(
    state: int,
    action: int,
    next_state: int,
    next_done: int,
    reward: int,
    q_zero: int,
    q_one: int,
) -> None:
    """Exercise state decoding, terminal targets, and saturating bootstrap."""
    values = [((index * 5) + 3) % 8 for index in range(32)]
    values[2 * next_state] = q_zero
    values[2 * next_state + 1] = q_one
    original = tuple(values)
    circuit = _update_circuit(original, state, 0, action, next_state, next_done, reward)
    counts = _run(circuit)
    observed = _decoded_counts(counts)
    expected = _encode_table(
        _expected_update(original, state, 0, action, next_state, next_done, reward)
    )
    preserved_inputs = (
        (reward << 11) | (next_done << 10) | (next_state << 6) | (action << 5) | state
    )
    assert observed == [(expected, 0, preserved_inputs)]


def test_old_done_masks_update_and_disabled_learning_keeps_table_fixed() -> None:
    values = tuple((index * 3) % 8 for index in range(32))
    for done_value, learning_enabled in ((1, True), (0, False)):
        circuit = _update_circuit(
            values,
            state_value=10,
            done_value=done_value,
            action_value=1,
            next_state_value=6,
            next_done_value=0,
            reward_value=1,
            learning_enabled=learning_enabled,
        )
        observed = _decoded_counts(_run(circuit))
        expected = _encode_table(
            _expected_update(
                values,
                10,
                done_value,
                1,
                6,
                0,
                1,
                learning_enabled=learning_enabled,
            )
        )
        assert observed[0][0] == expected
        assert observed[0][1] == 0
        preserved_inputs = (1 << 11) | (6 << 6) | (1 << 5) | (done_value << 4) | 10
        assert observed[0][2] == preserved_inputs


def _policy_circuit(
    state_value: int,
    q_zero: int,
    q_one: int,
    *,
    done_value: int = 0,
    epsilon: float = 0.0,
) -> QuantumCircuit:
    q_values = QuantumRegister(QUBIT_COUNT, "q")
    state = QuantumRegister(4, "state")
    done = QuantumRegister(1, "done")
    action = QuantumRegister(1, "action")
    work = QuantumRegister(WORKSPACE_QUBITS, "work")
    circuit = QuantumCircuit(q_values, state, done, action, work)
    values = [0] * 32
    values[2 * state_value] = q_zero
    values[2 * state_value + 1] = q_one
    _set_bits(circuit, q_values, _encode_table(tuple(values)))
    _set_bits(circuit, state, state_value)
    _set_bits(circuit, done, done_value)
    append_policy(
        circuit,
        q_values,
        state,
        done[0],
        action[0],
        CartPoleLearnerWorkspace.from_register(work),
        epsilon=epsilon,
    )
    q_out = ClassicalRegister(QUBIT_COUNT, "q_out")
    action_out = ClassicalRegister(1, "action_out")
    work_out = ClassicalRegister(WORKSPACE_QUBITS, "work_out")
    circuit.add_register(q_out, action_out, work_out)
    circuit.measure(q_values, q_out)
    circuit.measure(action, action_out)
    circuit.measure(work, work_out)
    return circuit


def test_evaluation_selects_higher_value_and_cleans_workspace() -> None:
    counts = _run(_policy_circuit(13, 2, 6))
    assert len(counts) == 1
    outcome = next(iter(counts))
    fields = outcome.split()
    assert fields[0] == "0" * WORKSPACE_QUBITS
    assert fields[1] == "1"
    assert int(fields[2], 2) == _encode_table((0,) * 26 + (2, 6) + (0,) * 4)


@pytest.mark.parametrize("done_value", [0, 1])
def test_evaluation_ties_are_uniform_and_terminal_action_is_zero(
    done_value: int,
) -> None:
    counts = _run(_policy_circuit(6, 5, 5, done_value=done_value), shots=256)
    one_probability = (
        sum(count for bits, count in counts.items() if bits.split()[1] == "1") / 256
    )
    assert one_probability == pytest.approx(0.5 if not done_value else 0.0, abs=0.12)
    assert all(bits.split()[0] == "0" * WORKSPACE_QUBITS for bits in counts)


def test_training_probability_is_three_quarters_for_unique_greedy_action() -> None:
    counts = _run(_policy_circuit(11, 1, 6, epsilon=0.5), shots=512)
    one_probability = (
        sum(count for bits, count in counts.items() if bits.split()[1] == "1") / 512
    )
    assert one_probability == pytest.approx(0.75, abs=0.09)
    assert all(bits.split()[0] == "0" * WORKSPACE_QUBITS for bits in counts)


def test_workspace_requires_exactly_forty_distinct_qubits() -> None:
    work = QuantumRegister(WORKSPACE_QUBITS, "work")
    with pytest.raises(ValueError, match="exactly 40"):
        CartPoleLearnerWorkspace.from_register(work[:39])
    with pytest.raises(ValueError, match="distinct"):
        CartPoleLearnerWorkspace((work[0],) * WORKSPACE_QUBITS)


def test_three_bit_comparator_exhaustive_truth_table() -> None:
    """Check every ordered pair and verify the comparator clears its scratch."""
    left = QuantumRegister(3, "left")
    right = QuantumRegister(3, "right")
    flags = QuantumRegister(2, "flags")
    scratch = QuantumRegister(7, "scratch")
    circuit = QuantumCircuit(left, right, flags, scratch)
    for qubit in (*left, *right):
        circuit.h(qubit)
    _append_compare_three_bit_values(circuit, left, right, flags[0], flags[1], scratch)

    probabilities = Statevector.from_instruction(circuit).probabilities()
    observed = {
        basis_index
        for basis_index, probability in enumerate(probabilities)
        if probability > 1e-12
    }
    expected = set()
    for left_value in range(8):
        for right_value in range(8):
            greater = int(right_value > left_value)
            equal = int(right_value == left_value)
            expected.add(
                left_value | (right_value << 3) | (greater << 6) | (equal << 7)
            )
    assert observed == expected


def test_policy_rejects_unsupported_epsilon() -> None:
    circuit = _policy_circuit(0, 0, 0)
    q_values, state, done, action, work = circuit.qregs
    with pytest.raises(ValueError, match="epsilon"):
        append_policy(
            circuit,
            q_values,
            state,
            done[0],
            action[0],
            CartPoleLearnerWorkspace.from_register(work),
            epsilon=0.25,
        )
