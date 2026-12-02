"""Tests for the finite-state CartPole model and its reversible oracle."""

from __future__ import annotations

import math

import pytest
from qiskit import QuantumCircuit

from qpu_rl.cartpole_environment import (
    append_transition,
    decode_state,
    encode_state,
    initial_state_codes,
    model_spec,
    transition,
)


def _run_basis_circuit(
    circuit: QuantumCircuit, one_qubit_indices: set[int]
) -> list[int]:
    """Apply an X/CX/CCX circuit to a computational-basis bit list."""
    basis = [0] * circuit.num_qubits
    for index in one_qubit_indices:
        basis[index] = 1

    for instruction in circuit.data:
        operation = instruction.operation
        qubits = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
        if operation.name == "x":
            basis[qubits[0]] ^= 1
        elif operation.name == "cx":
            control, target = qubits
            basis[target] ^= basis[control]
        elif operation.name == "ccx":
            first_control, second_control, target = qubits
            basis[target] ^= basis[first_control] & basis[second_control]
        else:
            raise AssertionError(f"unexpected oracle gate {operation.name!r}")
    return basis


def _oracle_circuit() -> tuple[QuantumCircuit, range, int, int, range, int, int, range]:
    """Build one oracle circuit with separate input, output, and scratch bits."""
    state = range(0, 8)
    done = 8
    action = 9
    next_state = range(10, 18)
    next_done = 18
    reward = 19
    scratch = range(20, 29)
    circuit = QuantumCircuit(29)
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
    return circuit, state, done, action, next_state, next_done, reward, scratch


def test_all_256_state_codes_round_trip() -> None:
    """Every packed state decodes and re-encodes to the same center index."""
    for state in range(256):
        assert encode_state(decode_state(state)) == state


def test_quantization_uses_nearest_center_and_lower_tie() -> None:
    """Encoding selects nearest centers and resolves the x midpoint downward."""
    assert encode_state((-1.8, 0.0, 0.0, 0.0)) & 0b11 == 0
    tied_state = encode_state((-1.025, -0.1, -0.005, -0.025))
    assert tied_state & 0b11 == 0
    assert ((tied_state >> 2) & 0b11) == 1
    assert ((tied_state >> 4) & 0b11) == 1
    assert ((tied_state >> 6) & 0b11) == 1


def test_initial_supports_are_balanced_and_distinct() -> None:
    """Train and held-out starts use eight central codes with opposite x bins."""
    train = initial_state_codes("train")
    evaluation = initial_state_codes("eval")
    assert len(train) == len(set(train)) == 8
    assert len(evaluation) == len(set(evaluation)) == 8
    assert train == tuple(sorted(train))
    assert evaluation == tuple(sorted(evaluation))
    assert {state & 0b11 for state in train} == {1}
    assert {state & 0b11 for state in evaluation} == {2}
    for states in (train, evaluation):
        for state in states:
            assert all(((state >> shift) & 0b11) in (1, 2) for shift in (2, 4, 6))
    with pytest.raises(ValueError, match="split"):
        initial_state_codes("test")  # type: ignore[arg-type]


def test_action_changes_cart_and_pole_velocity_bins() -> None:
    """Opposite forces produce different velocity and angular-rate bins."""
    state = initial_state_codes("train")[0]
    left_next, left_done, left_reward = transition(state, 0, 0)
    right_next, right_done, right_reward = transition(state, 0, 1)
    assert left_done == right_done == 0
    assert left_reward == right_reward == 1
    assert left_next != right_next
    assert ((left_next >> 2) & 0b11) == 0
    assert ((right_next >> 2) & 0b11) == 3
    assert ((left_next >> 6) & 0b11) == 3
    assert ((right_next >> 6) & 0b11) == 0


def test_cartpole_path_has_survival_and_failure_sequences() -> None:
    """The grid has both a six-step survivor and an active failure trajectory."""
    start = initial_state_codes("train")[0]
    state = start
    for action in (0, 1, 0, 1, 0, 1):
        state, done, reward = transition(state, 0, action)
        assert done == 0
        assert reward == 1

    state = start
    for step, action in enumerate((0, 0, 0)):
        state, done, reward = transition(state, 0, action)
        assert reward == 1
        if step < 2:
            assert done == 0
    assert done == 1
    assert transition(state, 1, 1) == (state, 1, 0)


def test_failure_uses_strict_continuous_thresholds_and_active_reward() -> None:
    """An outer-angle state can fail during an active hold and earns one point."""
    state = encode_state((0.05, 0.1, 0.18, 1.0))
    next_state, done, reward = transition(state, 0, 1)
    assert done == 1
    assert reward == 1
    assert transition(next_state, 1, 0) == (next_state, 1, 0)


def test_model_spec_records_equations_provenance_and_gate_plan() -> None:
    """The report records the physical source and bounded shared ANF workspace."""
    spec = model_spec()
    assert spec["physics"]["integrator"] == "explicit Euler"
    assert "Gymnasium" in spec["physics"]["source"]
    assert "cos(theta)^2" in spec["physics"]["equations"]["theta_acceleration"]
    assert spec["physics"]["action_hold_euler_steps"] == 5
    assert spec["circuit_oracle"]["clean_scratch_qubits_required"] == 9
    assert spec["circuit_oracle"]["shared_nonempty_prefix_nodes"] <= 511


def test_transition_oracle_matches_all_basis_inputs_and_cleans_workspace() -> None:
    """The gate oracle matches every state/action/done row and clears scratch."""
    (
        circuit,
        state_qubits,
        done_qubit,
        action_qubit,
        next_state_qubits,
        next_done_qubit,
        reward_qubit,
        scratch_qubits,
    ) = _oracle_circuit()
    assert set(instruction.operation.name for instruction in circuit.data) <= {
        "x",
        "cx",
        "ccx",
    }

    for done in (0, 1):
        for action in (0, 1):
            for state in range(256):
                input_ones = {
                    state_qubits[bit] for bit in range(8) if (state >> bit) & 1
                }
                if done:
                    input_ones.add(done_qubit)
                if action:
                    input_ones.add(action_qubit)
                result = _run_basis_circuit(circuit, input_ones)

                expected_state, expected_done, expected_reward = transition(
                    state, done, action
                )
                actual_state = sum(
                    result[next_state_qubits[bit]] << bit for bit in range(8)
                )
                assert actual_state == expected_state
                assert result[next_done_qubit] == expected_done
                assert result[reward_qubit] == expected_reward
                assert [result[bit] for bit in state_qubits] == [
                    (state >> bit) & 1 for bit in range(8)
                ]
                assert result[done_qubit] == done
                assert result[action_qubit] == action
                assert all(result[bit] == 0 for bit in scratch_qubits)


@pytest.mark.parametrize(
    ("state", "done", "action"),
    ((256, 0, 0), (-1, 0, 0), (0, 2, 0), (0, 0, 2)),
)
def test_transition_rejects_invalid_inputs(state: int, done: int, action: int) -> None:
    """The pure transition rejects values outside the finite-state interface."""
    with pytest.raises(ValueError):
        transition(state, done, action)


def test_invalid_state_values_and_circuit_shapes_are_rejected() -> None:
    """State helpers and circuit builders validate their public boundaries."""
    with pytest.raises(ValueError, match="state"):
        decode_state(256)
    with pytest.raises(ValueError, match="four"):
        encode_state((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite"):
        encode_state((math.inf, 0.0, 0.0, 0.0))

    circuit = QuantumCircuit(29)
    with pytest.raises(ValueError, match="eight"):
        append_transition(circuit, range(7), 7, 8, range(9, 16), 16, 17, range(18, 27))
    with pytest.raises(ValueError, match="nine"):
        append_transition(circuit, range(8), 8, 9, range(10, 18), 18, 19, range(20, 28))
