"""Truth-table and probability tests for the gate-based learner."""

from __future__ import annotations

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from qpu_rl.learner import LearnerWorkspace, append_policy, append_update


def _encode_q_table(values: tuple[int, int, int, int]) -> int:
    return sum(value << (2 * index) for index, value in enumerate(values))


def _set_bits(circuit: QuantumCircuit, register: QuantumRegister, value: int) -> None:
    for index, qubit in enumerate(register):
        if (value >> index) & 1:
            circuit.x(qubit)


def _update_circuit(
    q_table: tuple[int, int, int, int],
    state_value: int,
    done_value: int,
    action_value: int,
    next_state_value: int,
    next_done_value: int,
    reward_value: int,
    *,
    learning_enabled: bool = True,
    bootstrap_enabled: bool = True,
    workspace_value: int = 0,
) -> tuple[QuantumCircuit, QuantumRegister, QuantumRegister]:
    q_values = QuantumRegister(8, "q")
    state = QuantumRegister(1, "state")
    done = QuantumRegister(1, "done")
    action = QuantumRegister(1, "action")
    next_state = QuantumRegister(1, "next_state")
    next_done = QuantumRegister(1, "next_done")
    reward = QuantumRegister(2, "reward")
    work = QuantumRegister(4, "work")
    circuit = QuantumCircuit(
        q_values, state, done, action, next_state, next_done, reward, work
    )
    _set_bits(circuit, q_values, _encode_q_table(q_table))
    _set_bits(circuit, state, state_value)
    _set_bits(circuit, done, done_value)
    _set_bits(circuit, action, action_value)
    _set_bits(circuit, next_state, next_state_value)
    _set_bits(circuit, next_done, next_done_value)
    _set_bits(circuit, reward, reward_value)
    _set_bits(circuit, work, workspace_value)
    workspace = LearnerWorkspace.from_register(work)
    append_update(
        circuit,
        q_values,
        state[0],
        done[0],
        action[0],
        next_state[0],
        next_done[0],
        reward,
        workspace,
        learning_enabled=learning_enabled,
        bootstrap_enabled=bootstrap_enabled,
    )
    q_measured = ClassicalRegister(8, "q_out")
    work_measured = ClassicalRegister(4, "work_out")
    circuit.add_register(q_measured, work_measured)
    circuit.measure(q_values, q_measured)
    circuit.measure(work, work_measured)
    return circuit, q_values, work


def _run_single_shot(circuit: QuantumCircuit) -> dict[str, int]:
    simulator = AerSimulator(method="matrix_product_state")
    compiled = transpile(circuit, simulator, optimization_level=0)
    counts = simulator.run(compiled, shots=1, seed_simulator=178).result().get_counts()
    outcome = next(iter(counts))
    fields = outcome.split()
    return {
        "q": int(fields[-1], 2),
        "work": int(fields[-2], 2),
    }


def _expected_table_after_update(
    q_table: tuple[int, int, int, int],
    state_value: int,
    action_value: int,
    next_state_value: int,
    next_done_value: int,
    reward_value: int,
    *,
    done_value: int = 0,
    learning_enabled: bool = True,
    bootstrap_enabled: bool = True,
) -> tuple[int, int, int, int]:
    if done_value or not learning_enabled:
        return q_table
    if next_done_value:
        target = reward_value
    elif bootstrap_enabled:
        target = max(q_table[2 * next_state_value], q_table[2 * next_state_value + 1])
    else:
        target = 0
    output = list(q_table)
    output[2 * state_value + action_value] = target
    return tuple(output)  # type: ignore[return-value]


@pytest.mark.parametrize(
    ("next_state", "value_zero", "value_one"),
    [
        (next_state, value_zero, value_one)
        for next_state in range(2)
        for value_zero in range(4)
        for value_one in range(4)
    ],
)
def test_bootstrap_lookup_exhaustive(
    next_state: int, value_zero: int, value_one: int
) -> None:
    """Exercise all 32 state/Q-pair rows of the nonterminal max lookup."""
    table = [0, 0, 0, 0]
    table[2 * next_state] = value_zero
    table[2 * next_state + 1] = value_one
    selected_state = 1 - next_state
    table[2 * selected_state] = 3
    original = tuple(table)
    circuit, _, _ = _update_circuit(
        original,
        state_value=selected_state,
        done_value=0,
        action_value=0,
        next_state_value=next_state,
        next_done_value=0,
        reward_value=0,
    )
    expected = _expected_table_after_update(
        original, selected_state, 0, next_state, 0, 0
    )
    observed = _run_single_shot(circuit)
    assert observed["q"] == _encode_q_table(expected)
    assert observed["work"] == 0


@pytest.mark.parametrize("reward_value", range(4))
def test_terminal_update_uses_reward_and_changes_only_selected_entry(
    reward_value: int,
) -> None:
    table = (0, 1, 2, 3)
    circuit, _, _ = _update_circuit(table, 1, 0, 1, 0, 1, reward_value)
    expected = _expected_table_after_update(table, 1, 1, 0, 1, reward_value)
    observed = _run_single_shot(circuit)
    assert observed["q"] == _encode_q_table(expected)
    assert observed["work"] == 0


def test_old_done_masks_update_and_preserves_entire_q_table() -> None:
    table = (3, 2, 1, 0)
    circuit, _, _ = _update_circuit(table, 0, 1, 1, 1, 1, 3)
    observed = _run_single_shot(circuit)
    assert observed["q"] == _encode_q_table(table)
    assert observed["work"] == 0


def test_disabled_learning_keeps_table_fixed_and_clears_workspace() -> None:
    table = (3, 2, 1, 0)
    circuit, _, work = _update_circuit(
        table,
        0,
        0,
        1,
        1,
        1,
        3,
        learning_enabled=False,
        workspace_value=15,
    )
    observed = _run_single_shot(circuit)
    assert observed["q"] == _encode_q_table(table)
    assert observed["work"] == 0


def test_non_bootstrapping_ablation_uses_zero_for_nonterminal_target() -> None:
    table = (1, 3, 2, 0)
    circuit, _, _ = _update_circuit(
        table,
        state_value=0,
        done_value=0,
        action_value=1,
        next_state_value=1,
        next_done_value=0,
        reward_value=3,
        bootstrap_enabled=False,
    )
    expected = _expected_table_after_update(
        table, 0, 1, 1, 0, 3, bootstrap_enabled=False
    )
    assert _run_single_shot(circuit)["q"] == _encode_q_table(expected)


def _policy_circuit(
    value_zero: int,
    value_one: int,
    *,
    state_value: int = 0,
    done_value: int = 0,
    epsilon: float = 0.5,
) -> tuple[QuantumCircuit, QuantumRegister, QuantumRegister]:
    q_values = QuantumRegister(8, "q")
    state = QuantumRegister(1, "state")
    done = QuantumRegister(1, "done")
    action = QuantumRegister(1, "action")
    work = QuantumRegister(4, "work")
    circuit = QuantumCircuit(q_values, state, done, action, work)
    table = [0, 0, 0, 0]
    table[2 * state_value] = value_zero
    table[2 * state_value + 1] = value_one
    _set_bits(circuit, q_values, _encode_q_table(tuple(table)))
    _set_bits(circuit, state, state_value)
    _set_bits(circuit, done, done_value)
    workspace = LearnerWorkspace.from_register(work)
    append_policy(
        circuit,
        q_values,
        state[0],
        done[0],
        action[0],
        workspace,
        epsilon=epsilon,
    )
    return circuit, action, work


def _exact_policy_probability_one(
    circuit: QuantumCircuit, action: QuantumRegister
) -> float:
    """Compute the action marginal before coin resets, which preserve it."""
    coherent = QuantumCircuit(*circuit.qregs)
    for instruction in circuit.data:
        if instruction.operation.name != "reset":
            coherent.append(
                instruction.operation, instruction.qubits, instruction.clbits
            )
    statevector = Statevector.from_instruction(coherent)
    action_index = coherent.find_bit(action[0]).index
    return float(statevector.probabilities([action_index])[1])


@pytest.mark.parametrize(
    ("q0", "q1", "epsilon", "expected"),
    [
        (3, 1, 0.5, 0.25),
        (1, 3, 0.5, 0.75),
        (2, 2, 0.5, 0.5),
        (3, 1, 0.0, 0.0),
        (1, 3, 0.0, 1.0),
        (2, 2, 0.0, 0.5),
    ],
)
def test_policy_exact_probabilities(
    q0: int, q1: int, epsilon: float, expected: float
) -> None:
    circuit, action, _ = _policy_circuit(q0, q1, epsilon=epsilon)
    assert _exact_policy_probability_one(circuit, action) == pytest.approx(expected)


def test_done_policy_outputs_zero_and_resets_random_coins() -> None:
    circuit, action, work = _policy_circuit(0, 3, done_value=1, epsilon=0.5)
    action_out = ClassicalRegister(1, "action_out")
    work_out = ClassicalRegister(4, "work_out")
    circuit.add_register(action_out, work_out)
    circuit.measure(action, action_out)
    circuit.measure(work, work_out)
    simulator = AerSimulator(method="matrix_product_state")
    compiled = transpile(circuit, simulator, optimization_level=0)
    counts = simulator.run(compiled, shots=256, seed_simulator=23).result().get_counts()
    assert set(counts) == {"0000 0"}


def test_training_policy_sample_matches_exact_probability() -> None:
    circuit, action, work = _policy_circuit(1, 3, epsilon=0.5)
    action_out = ClassicalRegister(1, "action_out")
    work_out = ClassicalRegister(4, "work_out")
    circuit.add_register(action_out, work_out)
    circuit.measure(action, action_out)
    circuit.measure(work, work_out)
    simulator = AerSimulator(method="matrix_product_state")
    compiled = transpile(circuit, simulator, optimization_level=0)
    counts = (
        simulator.run(compiled, shots=4096, seed_simulator=47).result().get_counts()
    )
    probability_one = (
        sum(
            count for bitstring, count in counts.items() if bitstring.split()[-1] == "1"
        )
        / 4096
    )
    assert probability_one == pytest.approx(0.75, abs=0.035)
    assert all(bitstring.split()[0] == "0000" for bitstring in counts)


def test_policy_rejects_unsupported_epsilon() -> None:
    circuit, action, work = _policy_circuit(0, 0)
    with pytest.raises(ValueError, match="epsilon"):
        append_policy(
            circuit,
            QuantumRegister(8, "extra"),
            QuantumRegister(1, "state_extra")[0],
            QuantumRegister(1, "done_extra")[0],
            action[0],
            LearnerWorkspace.from_register(work),
            epsilon=0.25,
        )


def test_workspace_requires_four_distinct_qubits() -> None:
    register = QuantumRegister(4, "work")
    with pytest.raises(ValueError, match="distinct"):
        LearnerWorkspace((register[0], register[0], register[2], register[3]))
