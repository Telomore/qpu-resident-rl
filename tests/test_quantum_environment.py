"""Small-system quantum checks for the scalable environment circuits."""

from collections.abc import Callable
from itertools import product

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Statevector, state_fidelity

from qpu_rl.quantum_environment import (
    append_bell_probe,
    append_ghz_candidate,
    append_ghz_verifier,
    append_selected_entangler,
)


def _basis_probability(state: Statevector, predicate: Callable[[int], bool]) -> float:
    """Sum statevector probabilities for basis indices accepted by predicate."""
    return sum(
        abs(amplitude) ** 2
        for basis_index, amplitude in enumerate(state.data)
        if predicate(basis_index)
    )


@pytest.mark.parametrize("good_action", (0, 1))
@pytest.mark.parametrize("policy_action", (0, 1))
def test_bell_probe_reward_matches_independent_statevector_calculation(
    good_action: int, policy_action: int
) -> None:
    """Probe reward is certain for CX and one quarter for CZ, either mapping."""
    circuit = QuantumCircuit(4)
    if policy_action:
        circuit.x(2)
    append_bell_probe(
        circuit,
        left=0,
        right=1,
        policy_high=2,
        reward=3,
        good_action=good_action,
    )

    state = Statevector.from_instruction(circuit)
    reward_probability = _basis_probability(state, lambda index: (index >> 3) & 1 == 1)
    expected = 1.0 if policy_action == good_action else 0.25
    assert reward_probability == pytest.approx(expected, abs=1e-12)

    # The policy is a preserved input. For a successful action, decoding returns
    # the pair to 00. For the CZ action, the decoder has four equiprobable outputs.
    decoded_pair_probabilities = [
        _basis_probability(
            state,
            lambda index, pair=pair: (
                (index & 0b11) == pair and ((index >> 2) & 1) == policy_action
            ),
        )
        for pair in range(4)
    ]
    if policy_action == good_action:
        assert decoded_pair_probabilities == pytest.approx([1, 0, 0, 0], abs=1e-12)
    else:
        assert decoded_pair_probabilities == pytest.approx([0.25] * 4, abs=1e-12)


@pytest.mark.parametrize("good_action", (0, 1))
@pytest.mark.parametrize("policy_action", (0, 1))
@pytest.mark.parametrize(("left_value", "right_value"), list(product((0, 1), repeat=2)))
def test_selected_entangler_matches_its_action_bank(
    good_action: int,
    policy_action: int,
    left_value: int,
    right_value: int,
) -> None:
    """Selected gates apply CX or CZ and leave the policy basis bit unchanged."""
    circuit = QuantumCircuit(3)
    for value, qubit in (
        (left_value, 0),
        (right_value, 1),
        (policy_action, 2),
    ):
        if value:
            circuit.x(qubit)
    append_selected_entangler(circuit, 0, 1, 2, good_action)
    # Basis probabilities cannot detect CZ's phase, so use an independent
    # primitive-gate reference to check both the computational result and phase.
    state = Statevector.from_instruction(circuit)
    expected = QuantumCircuit(3)
    for value, qubit in (
        (left_value, 0),
        (right_value, 1),
        (policy_action, 2),
    ):
        if value:
            expected.x(qubit)
    if policy_action == good_action:
        expected.cx(0, 1)
    else:
        expected.cz(0, 1)
    reference = Statevector.from_instruction(expected)
    assert state.equiv(reference)


def test_selected_entangler_preserves_policy_coherence_when_actions_agree() -> None:
    """The policy register is not measured or overwritten by selection logic."""
    circuit = QuantumCircuit(3)
    circuit.h(2)
    # Both bank elements act as identity when left=0, so the policy coherence
    # itself is an observable check of preservation across the selector.
    append_selected_entangler(circuit, 0, 1, 2, good_action=0)
    state = Statevector.from_instruction(circuit)
    assert state.equiv(Statevector.from_label("+00"))


@pytest.mark.parametrize("system_size", (1, 2, 3))
def test_ghz_verifier_matches_all_small_action_patterns(system_size: int) -> None:
    """Exact verifier fidelity is one only when every edge selects CX."""
    edge_count = system_size - 1
    patterns = list(product((0, 1), repeat=edge_count))
    for good_actions in patterns:
        for actions in patterns:
            circuit = QuantumCircuit(system_size + edge_count)
            system = list(range(system_size))
            policy_highs = list(range(system_size, system_size + edge_count))
            for action, policy_qubit in zip(actions, policy_highs, strict=True):
                if action:
                    circuit.x(policy_qubit)
            append_ghz_candidate(circuit, system, policy_highs, good_actions)
            append_ghz_verifier(circuit, system)

            state = Statevector.from_instruction(circuit)
            zero_probability = _basis_probability(
                state, lambda index: index & ((1 << system_size) - 1) == 0
            )
            expected = 1.0 if actions == good_actions else 0.25
            assert zero_probability == pytest.approx(expected, abs=1e-12)


def test_ghz_phase_flip_fails_global_fidelity_check() -> None:
    """A phase flip has perfect basis correlations but zero GHZ fidelity."""
    system = [0, 1, 2]
    circuit = QuantumCircuit(5)
    policy_highs = [3, 4]
    circuit.x(policy_highs[0])
    circuit.x(policy_highs[1])
    append_ghz_candidate(circuit, system, policy_highs, [1, 1])
    circuit.z(system[-1])

    candidate_state = Statevector.from_instruction(circuit)
    candidate_probabilities = candidate_state.probabilities(qargs=system)
    assert candidate_probabilities[0] == pytest.approx(0.5)
    assert candidate_probabilities[-1] == pytest.approx(0.5)

    append_ghz_verifier(circuit, system)

    state = Statevector.from_instruction(circuit)
    zero_probability = _basis_probability(state, lambda index: index == 0)
    assert zero_probability == pytest.approx(0.0, abs=1e-12)


def test_basis_correlated_mixture_has_only_half_ghz_fidelity() -> None:
    """A classical all-zero/all-one mixture does not establish GHZ coherence."""
    system_size = 3
    preparation = QuantumCircuit(system_size)
    preparation.h(0)
    preparation.cx(0, 1)
    preparation.cx(1, 2)
    ghz_state = Statevector.from_instruction(preparation)
    probabilities = ghz_state.probabilities()
    assert probabilities[0] == pytest.approx(0.5)
    assert probabilities[-1] == pytest.approx(0.5)
    assert np.count_nonzero(probabilities) == 2

    classical_mixture = DensityMatrix(np.diag(probabilities))
    assert state_fidelity(ghz_state, classical_mixture) == pytest.approx(0.5)


def test_invalid_action_and_ghz_shapes_are_rejected() -> None:
    """Circuit builders reject invalid action labels and edge dimensions."""
    with pytest.raises(ValueError, match="good_action"):
        append_selected_entangler(QuantumCircuit(3), 0, 1, 2, 2)
    with pytest.raises(ValueError, match="N - 1"):
        append_ghz_candidate(QuantumCircuit(2), [0, 1], [], [0])
    with pytest.raises(ValueError, match="at least one"):
        append_ghz_verifier(QuantumCircuit(1), [])
