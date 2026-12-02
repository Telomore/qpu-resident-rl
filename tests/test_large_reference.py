"""Tests for the exact many-qubit reference and target-state verification."""

from __future__ import annotations

import json
from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Statevector

from qpu_rl.large_reference import (
    confidence_distribution,
    expected_metrics,
    switch_distribution,
)


def test_confidence_distribution_has_exact_initial_and_one_step_laws() -> None:
    initial = {0: Fraction(0), 1: Fraction(1), 2: Fraction(0), 3: Fraction(0)}
    assert confidence_distribution(0, good_action=0) == initial
    assert confidence_distribution(0, good_action=1) == initial
    assert confidence_distribution(1, good_action=0) == {
        0: Fraction(1),
        1: Fraction(0),
        2: Fraction(0),
        3: Fraction(0),
    }
    assert confidence_distribution(1, good_action=1) == {
        0: Fraction(1, 4),
        1: Fraction(0),
        2: Fraction(3, 4),
        3: Fraction(0),
    }


def test_confidence_chain_stays_normalized_and_learns_both_labels() -> None:
    for good_action in (0, 1):
        for episodes in range(9):
            distribution = confidence_distribution(episodes, good_action)
            assert set(distribution) == {0, 1, 2, 3}
            assert all(probability >= 0 for probability in distribution.values())
            assert sum(distribution.values(), Fraction(0)) == 1

        initial_correct_probability = _correct_action_probability(
            confidence_distribution(0, good_action), good_action
        )
        trained_correct_probability = _correct_action_probability(
            confidence_distribution(8, good_action), good_action
        )
        if good_action == 0:
            assert trained_correct_probability == initial_correct_probability == 1
        else:
            assert trained_correct_probability > initial_correct_probability


def test_learning_disabled_keeps_initial_confidence_even_with_inverted_reward() -> None:
    expected = {0: Fraction(0), 1: Fraction(1), 2: Fraction(0), 3: Fraction(0)}
    for good_action in (0, 1):
        for inverted in (False, True):
            assert (
                confidence_distribution(
                    100,
                    good_action,
                    learning_enabled=False,
                    invert_reward=inverted,
                )
                == expected
            )


def test_inverted_reward_is_a_negative_control_for_both_action_labels() -> None:
    normal = confidence_distribution(8, good_action=1)
    inverted = confidence_distribution(8, good_action=1, invert_reward=True)
    normal_correct = _correct_action_probability(normal, good_action=1)
    inverted_correct = _correct_action_probability(inverted, good_action=1)
    assert inverted_correct < normal_correct


def test_expected_metrics_are_exact_json_safe_and_use_alternating_defaults() -> None:
    metrics = expected_metrics(system_qubits=4, episodes=0)
    json.dumps(metrics)

    assert metrics["good_actions"] == [1, 0, 1]
    assert metrics["per_edge_correct_probability"] == ["0", "1", "0"]
    assert metrics["all_edges_correct_probability"] == "0"
    assert metrics["global_fidelity"] == "1/4"
    edge_metrics = metrics["confidence_probabilities"]
    assert isinstance(edge_metrics, list)
    assert [edge["confidence_probabilities"] for edge in edge_metrics] == [
        {"0": "0", "1": "1", "2": "0", "3": "0"},
        {"0": "0", "1": "1", "2": "0", "3": "0"},
        {"0": "0", "1": "1", "2": "0", "3": "0"},
    ]


def test_expected_metrics_frozen_and_all_correct_cases() -> None:
    frozen = expected_metrics(
        system_qubits=3,
        episodes=8,
        good_actions=(0, 0),
        learning_enabled=False,
    )
    assert frozen["per_edge_correct_probability"] == ["1", "1"]
    assert frozen["all_edges_correct_probability"] == "1"
    assert frozen["global_fidelity"] == "1"

    learned = expected_metrics(
        system_qubits=2,
        episodes=8,
        good_actions=(1,),
    )
    assert Fraction(learned["per_edge_correct_probability"][0]) > Fraction(0)
    assert Fraction(learned["global_fidelity"]) > Fraction(1, 4)


@pytest.mark.parametrize(
    ("episodes", "good_action", "learning_enabled", "invert_reward"),
    (
        (-1, 0, True, False),
        (True, 0, True, False),
        (1.5, 0, True, False),
        (1, 2, True, False),
        (1, False, True, False),
        (1, 0, 1, False),
        (1, 0, True, 0),
    ),
)
def test_confidence_distribution_rejects_invalid_inputs(
    episodes: object,
    good_action: object,
    learning_enabled: object,
    invert_reward: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        confidence_distribution(
            episodes,  # type: ignore[arg-type]
            good_action,  # type: ignore[arg-type]
            learning_enabled=learning_enabled,  # type: ignore[arg-type]
            invert_reward=invert_reward,  # type: ignore[arg-type]
        )


def test_switch_distribution_has_exact_initial_and_one_step_laws() -> None:
    initial = {0: Fraction(1), 1: Fraction(0)}
    assert switch_distribution(0, good_action=0) == initial
    assert switch_distribution(0, good_action=1) == initial
    assert switch_distribution(1, good_action=0) == {
        0: Fraction(1),
        1: Fraction(0),
    }
    assert switch_distribution(1, good_action=1) == {
        0: Fraction(1, 4),
        1: Fraction(3, 4),
    }


def test_switch_distribution_exact_error_rate_and_inverted_reward() -> None:
    for episodes in range(9):
        wrong_probability = switch_distribution(episodes, good_action=1)[0]
        assert wrong_probability == Fraction(1, 4**episodes)
        assert (
            sum(switch_distribution(episodes, good_action=1).values(), Fraction(0)) == 1
        )

    assert switch_distribution(8, good_action=0) == {
        0: Fraction(1),
        1: Fraction(0),
    }
    assert switch_distribution(1, good_action=0, invert_reward=True) == {
        0: Fraction(0),
        1: Fraction(1),
    }
    assert switch_distribution(1, good_action=1, invert_reward=True) == {
        0: Fraction(3, 4),
        1: Fraction(1, 4),
    }
    assert switch_distribution(9, 1, learning_enabled=False) == {
        0: Fraction(1),
        1: Fraction(0),
    }


@pytest.mark.parametrize(
    ("episodes", "good_action", "learning_enabled", "invert_reward"),
    (
        (-1, 0, True, False),
        (True, 0, True, False),
        (1.5, 0, True, False),
        (1, 2, True, False),
        (1, False, True, False),
        (1, 0, 1, False),
        (1, 0, True, 0),
    ),
)
def test_switch_distribution_rejects_invalid_inputs(
    episodes: object,
    good_action: object,
    learning_enabled: object,
    invert_reward: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        switch_distribution(
            episodes,  # type: ignore[arg-type]
            good_action,  # type: ignore[arg-type]
            learning_enabled=learning_enabled,  # type: ignore[arg-type]
            invert_reward=invert_reward,  # type: ignore[arg-type]
        )


def test_one_bit_expected_metrics_preserve_exact_factorized_global_score() -> None:
    metrics = expected_metrics(
        system_qubits=3,
        episodes=2,
        good_actions=(1, 0),
        policy_bits=1,
    )
    json.dumps(metrics)
    assert metrics["policy_bits"] == 1
    assert metrics["per_edge_correct_probability"] == ["15/16", "1"]
    assert metrics["all_edges_correct_probability"] == "15/16"
    assert metrics["global_fidelity"] == "61/64"
    assert [
        edge["confidence_probabilities"] for edge in metrics["confidence_probabilities"]
    ] == [
        {"0": "1/16", "1": "15/16"},
        {"0": "1", "1": "0"},
    ]


def test_one_bit_frozen_and_inverted_metrics_follow_action_mapping() -> None:
    frozen = expected_metrics(
        system_qubits=3,
        episodes=8,
        good_actions=(1, 0),
        learning_enabled=False,
        policy_bits=1,
    )
    assert frozen["per_edge_correct_probability"] == ["0", "1"]
    assert frozen["all_edges_correct_probability"] == "0"
    assert frozen["global_fidelity"] == "1/4"

    inverted = expected_metrics(
        system_qubits=2,
        episodes=1,
        good_actions=(0,),
        invert_reward=True,
        policy_bits=1,
    )
    assert inverted["per_edge_correct_probability"] == ["0"]
    assert inverted["confidence_probabilities"][0]["confidence_probabilities"] == {
        "0": "0",
        "1": "1",
    }


@pytest.mark.parametrize("policy_bits", (0, 3, False, 1.0))
def test_expected_metrics_rejects_invalid_policy_width(policy_bits: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        expected_metrics(3, 2, policy_bits=policy_bits)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("system_qubits", "episodes", "good_actions"),
    (
        (1, 0, None),
        (True, 0, None),
        (2, -1, None),
        (3, 0, (0,)),
        (3, 0, (0, 2)),
        (3, 0, (0, False)),
    ),
)
def test_expected_metrics_rejects_invalid_inputs(
    system_qubits: object,
    episodes: object,
    good_actions: object,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        expected_metrics(
            system_qubits,  # type: ignore[arg-type]
            episodes,  # type: ignore[arg-type]
            good_actions=good_actions,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("system_qubits", range(2, 6))
def test_inverse_ghz_projector_matches_all_action_patterns(
    system_qubits: int,
) -> None:
    """Check exact assembly fidelity for every small-system gate pattern."""
    good_actions = tuple((edge + 1) % 2 for edge in range(system_qubits - 1))
    target_verifier = _inverse_ghz_circuit(system_qubits)

    for actions in product((0, 1), repeat=system_qubits - 1):
        candidate = QuantumCircuit(system_qubits)
        candidate.h(0)
        for edge, action in enumerate(actions):
            _append_entangler(candidate, edge, action, good_actions[edge])
        candidate.compose(target_verifier, inplace=True)

        all_correct = all(
            action == good_actions[edge] for edge, action in enumerate(actions)
        )
        expected_probability = 1.0 if all_correct else 0.25
        probability = float(Statevector.from_instruction(candidate).probabilities()[0])
        assert probability == pytest.approx(expected_probability, abs=1e-12)


@pytest.mark.parametrize("good_action", (0, 1))
def test_bell_probe_reward_probability_comes_from_quantum_state(
    good_action: int,
) -> None:
    for action, expected_success in ((good_action, 1.0), (1 - good_action, 0.25)):
        circuit = QuantumCircuit(2)
        circuit.h(0)
        _append_entangler(circuit, 0, action, good_action)
        circuit.cx(0, 1)
        circuit.h(0)
        probability = float(Statevector.from_instruction(circuit).probabilities()[0])
        assert probability == pytest.approx(expected_success, abs=1e-12)


def test_phase_flip_and_incoherent_mixture_fail_global_coherence_check() -> None:
    system_qubits = 4
    preparation = QuantumCircuit(system_qubits)
    preparation.h(0)
    for edge in range(system_qubits - 1):
        preparation.cx(edge, edge + 1)
    inverse = _inverse_ghz_circuit(system_qubits)

    phase_flipped = preparation.copy()
    phase_flipped.z(0)
    phase_flipped.compose(inverse, inplace=True)
    phase_flip_probability = float(
        Statevector.from_instruction(phase_flipped).probabilities()[0]
    )
    assert phase_flip_probability == pytest.approx(0.0, abs=1e-12)

    ghz_amplitudes = Statevector.from_instruction(preparation).data
    incoherent_density = DensityMatrix(np.diag(np.abs(ghz_amplitudes) ** 2))
    decoded_mixture = incoherent_density.evolve(inverse)
    mixture_probability = float(decoded_mixture.probabilities()[0])
    assert mixture_probability == pytest.approx(0.5, abs=1e-12)


def _correct_action_probability(
    distribution: dict[int, Fraction], good_action: int
) -> Fraction:
    return sum(
        (
            probability
            for confidence, probability in distribution.items()
            if int(confidence >= 2) == good_action
        ),
        start=Fraction(0),
    )


def _append_entangler(
    circuit: QuantumCircuit, edge: int, action: int, good_action: int
) -> None:
    if action == good_action:
        circuit.cx(edge, edge + 1)
    else:
        circuit.cz(edge, edge + 1)


def _inverse_ghz_circuit(system_qubits: int) -> QuantumCircuit:
    inverse = QuantumCircuit(system_qubits)
    for edge in reversed(range(system_qubits - 1)):
        inverse.cx(edge, edge + 1)
    inverse.h(0)
    return inverse
