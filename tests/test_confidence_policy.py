"""Exhaustive tests for the two-bit confidence policy update."""

from __future__ import annotations

import math

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from qpu_rl.confidence_policy import append_confidence_update, append_switch_update

_TRANSITIONS = {
    (0, 0): 1,
    (0, 1): 0,
    (1, 0): 2,
    (1, 1): 0,
    (2, 0): 1,
    (2, 1): 3,
    (3, 0): 2,
    (3, 1): 3,
}


def _run_switch(
    policy_value: int,
    reward_value: int,
    *,
    learning_enabled: bool = True,
    invert_reward: bool = False,
) -> tuple[int, int]:
    policy = QuantumRegister(1, "policy")
    reward = QuantumRegister(1, "reward")
    circuit = QuantumCircuit(policy, reward)
    _set_integer(circuit, policy, policy_value)
    _set_integer(circuit, reward, reward_value)
    append_switch_update(
        circuit,
        policy[0],
        reward[0],
        learning_enabled=learning_enabled,
        invert_reward=invert_reward,
    )
    measured = ClassicalRegister(2, "out")
    circuit.add_register(measured)
    circuit.measure([policy[0], reward[0]], measured)
    simulator = AerSimulator(method="matrix_product_state")
    compiled = transpile(circuit, simulator, optimization_level=0, seed_transpiler=31)
    counts = simulator.run(compiled, shots=1, seed_simulator=47).result().get_counts()
    outcome = int(next(iter(counts)), 2)
    return outcome & 1, (outcome >> 1) & 1


@pytest.mark.parametrize("policy_value", range(2))
@pytest.mark.parametrize("reward_value", range(2))
def test_switch_update_toggles_only_on_zero_reward(
    policy_value: int, reward_value: int
) -> None:
    """Exhaustively check policy and reward basis-state behavior."""
    expected = policy_value ^ (reward_value == 0)
    assert _run_switch(policy_value, reward_value) == (expected, reward_value)


@pytest.mark.parametrize("policy_value", range(2))
@pytest.mark.parametrize("reward_value", range(2))
def test_switch_inversion_toggles_on_opposite_reward(
    policy_value: int, reward_value: int
) -> None:
    """Reward inversion changes the update condition and preserves reward."""
    expected = policy_value ^ (reward_value == 1)
    assert _run_switch(policy_value, reward_value, invert_reward=True) == (
        expected,
        reward_value,
    )


def test_switch_disabled_learning_leaves_both_inputs_unchanged() -> None:
    """The frozen policy path emits no update gates."""
    assert _run_switch(0, 0, learning_enabled=False) == (0, 0)


@pytest.mark.parametrize("learning_enabled,invert_reward", [(1, False), (True, 0)])
def test_switch_update_rejects_non_boolean_flags(
    learning_enabled: object, invert_reward: object
) -> None:
    """Reject integers in fields that are documented as boolean flags."""
    policy = QuantumRegister(1, "policy")
    reward = QuantumRegister(1, "reward")
    with pytest.raises(TypeError):
        append_switch_update(
            QuantumCircuit(policy, reward),
            policy[0],
            reward[0],
            learning_enabled=learning_enabled,  # type: ignore[arg-type]
            invert_reward=invert_reward,  # type: ignore[arg-type]
        )


def test_switch_update_rejects_aliased_qubits() -> None:
    """Policy and reward cannot refer to the same physical qubit."""
    policy = QuantumRegister(1, "policy")
    with pytest.raises(ValueError, match="must be distinct"):
        append_switch_update(QuantumCircuit(policy), policy[0], policy[0])


def _set_integer(
    circuit: QuantumCircuit, register: QuantumRegister, value: int
) -> None:
    for index, qubit in enumerate(register):
        if (value >> index) & 1:
            circuit.x(qubit)


def _run_update(
    confidence_value: int,
    reward_value: int,
    *,
    learning_enabled: bool = True,
    invert_reward: bool = False,
    other_context_value: int = 2,
    workspace_value: int = 3,
) -> tuple[int, int, int, int]:
    confidence = QuantumRegister(2, "confidence")
    reward = QuantumRegister(1, "reward")
    other_context = QuantumRegister(2, "other")
    workspace = QuantumRegister(2, "work")
    circuit = QuantumCircuit(confidence, reward, other_context, workspace)
    _set_integer(circuit, confidence, confidence_value)
    _set_integer(circuit, reward, reward_value)
    _set_integer(circuit, other_context, other_context_value)
    _set_integer(circuit, workspace, workspace_value)

    append_confidence_update(
        circuit,
        confidence,
        reward[0],
        workspace,
        learning_enabled=learning_enabled,
        invert_reward=invert_reward,
    )

    measured = ClassicalRegister(7, "out")
    circuit.add_register(measured)
    circuit.measure([*confidence, *reward, *other_context, *workspace], measured)
    simulator = AerSimulator(method="matrix_product_state")
    compiled = transpile(circuit, simulator, optimization_level=0, seed_transpiler=31)
    counts = simulator.run(compiled, shots=1, seed_simulator=47).result().get_counts()
    outcome = next(iter(counts)).replace(" ", "")
    # The rightmost count-string digit is classical bit zero, so parsing the
    # string as an integer directly gives the expected little-endian layout.
    bits = int(outcome, 2)
    return (
        bits & 0b11,
        (bits >> 2) & 1,
        (bits >> 3) & 0b11,
        (bits >> 5) & 0b11,
    )


@pytest.mark.parametrize("confidence_value", range(4))
@pytest.mark.parametrize("reward_value", range(2))
def test_update_truth_table_preserves_inputs_and_clears_workspace(
    confidence_value: int, reward_value: int
) -> None:
    """Check all eight rows and preserve the reward and neighboring context."""
    confidence, reward, other_context, workspace = _run_update(
        confidence_value, reward_value
    )
    assert confidence == _TRANSITIONS[confidence_value, reward_value]
    assert reward == reward_value
    assert other_context == 2
    assert workspace == 0


def test_disabled_learning_only_clears_workspace() -> None:
    observed = _run_update(
        3,
        1,
        learning_enabled=False,
        other_context_value=1,
        workspace_value=3,
    )
    assert observed == (3, 1, 1, 0)


def test_reward_inversion_is_temporary_and_preserves_reward() -> None:
    confidence, reward, other_context, workspace = _run_update(
        1, 0, invert_reward=True, other_context_value=3
    )
    assert confidence == _TRANSITIONS[1, 1]
    assert reward == 0
    assert other_context == 3
    assert workspace == 0


def test_reward_superposition_remains_coherent_through_update() -> None:
    """A superposed reward produces the expected coherent conditional state."""
    confidence = QuantumRegister(2, "confidence")
    reward = QuantumRegister(1, "reward")
    workspace = QuantumRegister(2, "work")
    circuit = QuantumCircuit(confidence, reward, workspace)
    _set_integer(circuit, confidence, 2)
    circuit.h(reward[0])
    append_confidence_update(circuit, confidence, reward[0], workspace)
    circuit.save_statevector()

    simulator = AerSimulator(method="statevector")
    compiled = transpile(circuit, simulator, optimization_level=0, seed_transpiler=31)
    result = simulator.run(compiled, seed_simulator=47).result()
    state = Statevector(result.data(0)["statevector"]).data

    # For c=2, reward 0 maps to c=1 and reward 1 maps to c=3. In Qiskit's
    # little-endian basis order these are indices 1 and 7. The old confidence
    # value has been discarded and both workspace qubits are zero.
    assert state[1] == pytest.approx(1 / math.sqrt(2))
    assert state[7] == pytest.approx(1 / math.sqrt(2))
    probability_elsewhere = sum(
        abs(amplitude) ** 2
        for index, amplitude in enumerate(state)
        if index not in (1, 7)
    )
    assert probability_elsewhere == pytest.approx(0)


def test_invalid_register_lengths_raise() -> None:
    """Require exactly two confidence bits and two workspace bits."""
    confidence = QuantumRegister(2, "confidence")
    reward = QuantumRegister(1, "reward")
    workspace = QuantumRegister(2, "work")
    circuit = QuantumCircuit(confidence, reward, workspace)
    with pytest.raises(ValueError, match="exactly two qubits"):
        append_confidence_update(circuit, confidence[:1], reward[0], workspace)
    with pytest.raises(ValueError, match="exactly two qubits"):
        append_confidence_update(circuit, confidence, reward[0], workspace[:1])


@pytest.mark.parametrize("alias", ["confidence", "reward", "live_pair"])
def test_workspace_must_not_alias_live_qubits(alias: str) -> None:
    """Reject workspace overlap with the memory or reward input."""
    confidence = QuantumRegister(2, "confidence")
    reward = QuantumRegister(1, "reward")
    workspace = QuantumRegister(2, "work")
    circuit = QuantumCircuit(confidence, reward, workspace)
    if alias == "confidence":
        bad_workspace = [confidence[0], workspace[1]]
        bad_confidence = confidence
        bad_reward = reward[0]
    elif alias == "reward":
        bad_workspace = [reward[0], workspace[1]]
        bad_confidence = confidence
        bad_reward = reward[0]
    else:
        bad_workspace = workspace
        bad_confidence = [reward[0], confidence[0]]
        bad_reward = reward[0]

    with pytest.raises(ValueError):
        append_confidence_update(circuit, bad_confidence, bad_reward, bad_workspace)


def test_repeated_qubits_in_one_register_are_rejected() -> None:
    """Reject repeated confidence and workspace qubits."""
    confidence = QuantumRegister(2, "confidence")
    reward = QuantumRegister(1, "reward")
    workspace = QuantumRegister(2, "work")
    circuit = QuantumCircuit(confidence, reward, workspace)
    with pytest.raises(ValueError, match="confidence qubits must be distinct"):
        append_confidence_update(
            circuit, [confidence[0], confidence[0]], reward[0], workspace
        )
    with pytest.raises(ValueError, match="workspace qubits must be distinct"):
        append_confidence_update(
            circuit, confidence, reward[0], [workspace[0], workspace[0]]
        )
