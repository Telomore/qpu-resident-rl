"""Ideal end-to-end checks against the independent exact reference."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
from qiskit.circuit import QuantumCircuit

from qpu_rl.circuit import Experiment, build_circuit
from qpu_rl.environment import TaskSpec
from qpu_rl.execution import execute_simulator, summarize_counts
from qpu_rl.reference import return_distribution, train_and_evaluate

SHOTS = 1024
CONFIDENCE_FAILURE_PROBABILITY = 0.01


@pytest.mark.parametrize(
    ("episodes", "quit_action", "good_action", "learning", "bootstrap"),
    (
        (0, 0, 1, True, True),
        (2, 1, 0, True, True),
        (4, 0, 0, True, True),
        (4, 1, 1, True, True),
        (2, 0, 1, False, True),
        (2, 0, 1, True, False),
    ),
)
def test_ideal_resident_training_matches_exact_joint_reference(
    episodes: int,
    quit_action: int,
    good_action: int,
    learning: bool,
    bootstrap: bool,
) -> None:
    """Compare sampled final Q and return outcomes with an exact distribution."""
    config = Experiment(
        episodes=episodes,
        quit_action=quit_action,
        good_action=good_action,
        learning_enabled=learning,
        bootstrap_enabled=bootstrap,
    )
    circuit = build_circuit(config)
    _assert_no_classical_control(circuit)

    exact_joint = return_distribution(
        train_and_evaluate(
            episodes,
            TaskSpec(quit_action, good_action),
            learning_enabled=learning,
            bootstrap_enabled=bootstrap,
        )
    )
    result = execute_simulator(circuit, shots=SHOTS, seed=2401 + episodes)
    summary = summarize_counts(result["counts"], config.task)

    assert result["sampler_submissions"] == 1
    assert result["host_training_feedback_calls"] == 0
    assert summary["shots"] == SHOTS
    assert summary["trajectory_agreement"] == 1.0
    assert summary["nominal_return_counts"] == summary["return_counts"]

    observed_joint = _decode_joint_counts(summary["joint_counts"])
    assert set(observed_joint).issubset(exact_joint)
    total_variation = _total_variation(observed_joint, exact_joint, SHOTS)
    allowed_variation = _weissman_tv_bound(
        len(exact_joint), SHOTS, CONFIDENCE_FAILURE_PROBABILITY
    )
    assert total_variation <= allowed_variation

    if not learning or episodes == 0:
        assert set(summary["q_counts"]) == {"0,0,0,0"}


def test_memory_exposure_is_explicit_and_opt_in() -> None:
    plain = build_circuit(Experiment(episodes=1))
    exposed = build_circuit(Experiment(episodes=1, memory_exposure=True))

    assert plain.metadata["experiment"]["memory_exposure"] is False
    assert plain.count_ops().get("id", 0) == 0
    assert exposed.metadata["experiment"]["memory_exposure"] is True
    assert exposed.count_ops().get("id", 0) == 32


def _assert_no_classical_control(circuit: QuantumCircuit) -> None:
    """Require all classical bits to be passive measurement outputs."""
    assert circuit.count_ops().get("measure", 0) == 18
    assert all(
        not instruction.clbits or instruction.operation.name == "measure"
        for instruction in circuit.data
    )
    assert not any(
        instruction.operation.name
        in {"if_else", "switch_case", "while_loop", "for_loop"}
        for instruction in circuit.data
    )


def _decode_joint_counts(
    counts: dict[str, int],
) -> dict[tuple[tuple[int, ...], int], int]:
    """Decode summarized q0,q1,q2,q3;return count keys."""
    decoded: dict[tuple[tuple[int, ...], int], int] = {}
    for key, count in counts.items():
        q_values_text, return_text = key.split(";")
        q_values = tuple(int(value) for value in q_values_text.split(","))
        decoded[(q_values, int(return_text))] = count
    return decoded


def _total_variation(
    observed_counts: dict[tuple[tuple[int, ...], int], int],
    expected: dict[tuple[tuple[int, ...], int], Fraction],
    shots: int,
) -> float:
    """Calculate total variation distance for a sampled joint distribution."""
    return 0.5 * sum(
        abs(observed_counts.get(key, 0) / shots - float(probability))
        for key, probability in expected.items()
    )


def _weissman_tv_bound(support_size: int, shots: int, alpha: float) -> float:
    """Return a finite-sample multinomial TV bound at failure probability alpha.

    The Weissman L1 concentration bound gives
    P(TV >= t) <= (2**S - 2) * exp(-2 * n * t**2) for support size S.
    This test uses the support of the independently calculated exact law.
    """
    assert support_size > 1
    assert shots > 0
    assert 0 < alpha < 1
    log_prefactor = math.log((2**support_size) - 2)
    return min(1.0, math.sqrt((log_prefactor + math.log(1 / alpha)) / (2 * shots)))
