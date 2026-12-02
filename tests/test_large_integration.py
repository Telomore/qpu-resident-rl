"""Integration checks for resident many-qubit training and evaluation."""

from __future__ import annotations

from fractions import Fraction

import pytest

import qpu_rl.large_execution as large_execution
from qpu_rl.large_circuit import (
    LargeExperiment,
    build_large_circuit,
    summarize_large_counts,
)
from qpu_rl.large_execution import execute_large_simulator, profile_large_target
from qpu_rl.large_reference import expected_metrics

_TRAINING_CASES = tuple(
    (system_qubits, episodes) for system_qubits in (3, 4) for episodes in (0, 2, 4, 8)
)


@pytest.mark.parametrize(("system_qubits", "episodes"), _TRAINING_CASES)
def test_resident_training_matches_exact_policy_and_global_fidelity_marginals(
    system_qubits: int, episodes: int
) -> None:
    """Compare measured circuits with the independent factorized reference."""
    config = LargeExperiment(system_qubits=system_qubits, episodes=episodes)
    circuit = build_large_circuit(config)
    assert circuit.num_qubits == config.total_qubits
    assert circuit.metadata["host_training_feedback_calls"] == 0

    result = execute_large_simulator(
        circuit,
        shots=512,
        seed=1729 + 100 * system_qubits + episodes,
    )
    summary = summarize_large_counts(result["counts"], config)
    exact = expected_metrics(
        system_qubits,
        episodes,
        good_actions=config.labels,
    )

    assert result["sampler_submissions"] == 1
    assert result["host_training_feedback_calls"] == 0
    assert result["simulator"]["method"] == "matrix_product_state"
    assert result["simulator"]["max_bond_dimension"] is None
    assert summary["shots"] == 512
    inactive_initialization_qubits = 0 if episodes else 3
    assert result["resources"]["active_qubits"] == (
        config.total_qubits - inactive_initialization_qubits
    )

    expected_global_fidelity = float(Fraction(exact["global_fidelity"]))
    assert summary["observed_ghz_fidelity"] == pytest.approx(
        expected_global_fidelity, abs=0.09
    )

    assert summary["confidence_state_counts"] is not None
    assert len(summary["confidence_state_counts"]) == system_qubits - 1
    exact_edges = exact["confidence_probabilities"]
    for edge, exact_edge in enumerate(exact_edges):
        observed_counts = summary["confidence_state_counts"][edge]
        assert sum(observed_counts) == 512
        exact_confidences = exact_edge["confidence_probabilities"]
        for confidence, expected_probability in enumerate(exact_confidences.values()):
            empirical_probability = observed_counts[confidence] / 512
            assert empirical_probability == pytest.approx(
                float(Fraction(expected_probability)), abs=0.10
            )

        expected_correct_probability = float(
            Fraction(exact_edge["correct_action_probability"])
        )
        assert summary["edge_correct_policy_fractions"][edge] == pytest.approx(
            expected_correct_probability, abs=0.08
        )

    expected_all_correct = float(Fraction(exact["all_edges_correct_probability"]))
    assert summary["all_edge_policies_correct_fraction"] == pytest.approx(
        expected_all_correct, abs=0.09
    )


def test_inverted_reward_training_matches_negative_control_reference() -> None:
    config = LargeExperiment(
        system_qubits=3,
        episodes=4,
        invert_reward=True,
    )
    circuit = build_large_circuit(config)
    result = execute_large_simulator(circuit, shots=512, seed=1813)
    summary = summarize_large_counts(result["counts"], config)
    exact = expected_metrics(
        config.system_qubits,
        config.episodes,
        good_actions=config.labels,
        invert_reward=True,
    )

    assert summary["observed_ghz_fidelity"] == pytest.approx(
        float(Fraction(exact["global_fidelity"])), abs=0.09
    )
    for edge, exact_edge in enumerate(exact["confidence_probabilities"]):
        observed_counts = summary["confidence_state_counts"][edge]
        for confidence, expected_probability in enumerate(
            exact_edge["confidence_probabilities"].values()
        ):
            assert observed_counts[confidence] / 512 == pytest.approx(
                float(Fraction(expected_probability)), abs=0.10
            )


def test_frozen_learning_keeps_all_contexts_at_initial_confidence_one() -> None:
    config = LargeExperiment(
        system_qubits=4,
        episodes=8,
        learning_enabled=False,
    )
    result = execute_large_simulator(build_large_circuit(config), shots=16, seed=2029)
    summary = summarize_large_counts(result["counts"], config)

    assert summary["confidence_state_counts"] == [
        [0, 16, 0, 0],
        [0, 16, 0, 0],
        [0, 16, 0, 0],
    ]


def test_phase_flipped_all_correct_policy_has_zero_global_fidelity() -> None:
    config = LargeExperiment(
        system_qubits=3,
        episodes=0,
        good_actions=(0, 0),
        phase_flip=True,
    )
    result = execute_large_simulator(build_large_circuit(config), shots=16, seed=2081)
    summary = summarize_large_counts(result["counts"], config)

    assert summary["confidence_state_counts"] == [
        [0, 16, 0, 0],
        [0, 16, 0, 0],
    ]
    assert summary["global_target_projection_successes"] == 0
    assert summary["observed_ghz_fidelity"] == 0


def test_policy_memory_is_not_reset_during_training_or_evaluation() -> None:
    config = LargeExperiment(system_qubits=4, episodes=2)
    circuit = build_large_circuit(config)
    register_indices = {
        register.name: {circuit.find_bit(qubit).index for qubit in register}
        for register in circuit.qregs
    }
    system_indices = register_indices["system"]
    memory_indices = register_indices["policy"]
    workspace_indices = register_indices["update_work"]
    reward_indices = register_indices["reward"]
    all_indices = [
        *system_indices,
        *memory_indices,
        *workspace_indices,
        *reward_indices,
    ]
    assert len(memory_indices) == 2 * (config.system_qubits - 1)
    assert system_indices.isdisjoint(memory_indices)
    assert memory_indices.isdisjoint(workspace_indices)
    assert memory_indices.isdisjoint(reward_indices)
    assert workspace_indices.isdisjoint(reward_indices)
    assert len(all_indices) == len(set(all_indices)) == config.total_qubits

    reset_qubit_indices = {
        circuit.find_bit(qubit).index
        for instruction in circuit.data
        if instruction.operation.name == "reset"
        for qubit in instruction.qubits
    }
    assert reset_qubit_indices.isdisjoint(memory_indices)
    reward_qubit = next(iter(reward_indices))
    reward_resets = sum(
        instruction.operation.name == "reset"
        and circuit.find_bit(instruction.qubits[0]).index == reward_qubit
        for instruction in circuit.data
    )
    assert reward_resets == 2 * config.episodes * (config.system_qubits - 1)
    measured_qubit_indices = {
        circuit.find_bit(qubit).index
        for instruction in circuit.data
        if instruction.operation.name == "measure"
        for qubit in instruction.qubits
    }
    assert reward_indices.isdisjoint(measured_qubit_indices)


def test_32_qubit_public_mps_width_configuration_uses_one_sampler_submission() -> None:
    config = LargeExperiment(system_qubits=32, episodes=0)
    circuit = build_large_circuit(config)
    assert config.total_qubits == 97

    result = execute_large_simulator(circuit, shots=16, seed=2131)

    assert result["resources"]["width"] == 97
    # The shared update and reward workspace is unused when episodes is zero.
    assert result["resources"]["active_qubits"] == 94
    assert result["simulator"]["method"] == "matrix_product_state"
    assert result["simulator"]["advertised_simulator_qubits"] >= 97
    assert result["simulator"]["max_bond_dimension"] is None
    assert result["sampler_submissions"] == 1
    assert result["host_training_feedback_calls"] == 0


@pytest.mark.parametrize("episodes", (2, 4))
def test_one_bit_policy_training_matches_exact_metrics(episodes: int) -> None:
    config = LargeExperiment(
        system_qubits=3,
        episodes=episodes,
        policy_bits=1,
    )
    circuit = build_large_circuit(config)
    assert circuit.num_qubits == config.total_qubits == 2 * config.system_qubits

    result = execute_large_simulator(circuit, shots=512, seed=2200 + episodes)
    summary = summarize_large_counts(result["counts"], config)
    exact = expected_metrics(
        config.system_qubits,
        episodes,
        good_actions=config.labels,
        policy_bits=1,
    )

    assert result["sampler_submissions"] == 1
    assert result["host_training_feedback_calls"] == 0
    assert summary["policy_bits_per_edge"] == 1
    assert result["resources"]["active_qubits"] == config.total_qubits
    assert summary["observed_ghz_fidelity"] == pytest.approx(
        float(Fraction(exact["global_fidelity"])), abs=0.07
    )
    for edge, exact_edge in enumerate(exact["confidence_probabilities"]):
        observed_counts = summary["confidence_state_counts"][edge]
        assert len(observed_counts) == 2
        for policy, expected_probability in enumerate(
            exact_edge["confidence_probabilities"].values()
        ):
            assert observed_counts[policy] / 512 == pytest.approx(
                float(Fraction(expected_probability)), abs=0.07
            )


def test_64_system_qubit_one_bit_policy_mps_smoke() -> None:
    config = LargeExperiment(
        system_qubits=64,
        episodes=0,
        policy_bits=1,
    )
    circuit = build_large_circuit(config)
    assert config.total_qubits == circuit.num_qubits == 128

    result = execute_large_simulator(circuit, shots=8, seed=2269)
    summary = summarize_large_counts(result["counts"], config)

    assert result["resources"]["width"] == 128
    assert result["resources"]["active_qubits"] >= 127
    assert result["simulator"]["method"] == "matrix_product_state"
    assert result["simulator"]["advertised_simulator_qubits"] >= 128
    assert result["simulator"]["max_bond_dimension"] is None
    assert result["sampler_submissions"] == 1
    assert result["host_training_feedback_calls"] == 0
    assert summary["shots"] == 8
    assert len(summary["confidence_state_counts"]) == 63


def test_64_qubit_target_capacity_is_reported_without_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = LargeExperiment(system_qubits=64, episodes=0)
    circuit = build_large_circuit(config)
    assert config.total_qubits == circuit.num_qubits == 193

    def unexpected_compile(*args: object, **kwargs: object) -> None:
        pytest.fail("capacity check must return before target compilation")

    monkeypatch.setattr(large_execution, "profile_ibm_target", unexpected_compile)
    report = profile_large_target(circuit)

    assert report["status"] == "capacity_exceeded"
    assert report["required_qubits"] == 193
    assert report["available_qubits"] == 133
    assert report["instruction_compatible"] is False
