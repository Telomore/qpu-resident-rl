"""Tests for the independent exact classical RL reference."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

import qpu_rl.environment as environment
from qpu_rl.environment import TaskSpec
from qpu_rl.reference import (
    EvaluationOutcome,
    evaluation_distribution,
    evidence_summary,
    expected_return,
    return_distribution,
    train_and_evaluate,
    training_distribution,
)


def test_zero_episode_distribution_is_initial_table() -> None:
    assert training_distribution(0) == {(0, 0, 0, 0): Fraction(1)}


def test_one_episode_training_distribution_is_exact() -> None:
    assert training_distribution(1) == {
        (0, 0, 0, 0): Fraction(1, 4),
        (0, 0, 0, 3): Fraction(1, 4),
        (1, 0, 0, 0): Fraction(1, 2),
    }


def test_zero_table_greedy_evaluation_ties_are_uniform() -> None:
    outcomes = evaluation_distribution((0, 0, 0, 0))
    assert outcomes == {
        EvaluationOutcome((0,), (1,), 1): Fraction(1, 2),
        EvaluationOutcome((1, 0), (0, 0), 0): Fraction(1, 4),
        EvaluationOutcome((1, 1), (0, 3), 3): Fraction(1, 4),
    }
    assert sum(outcomes.values()) == 1


@pytest.mark.parametrize("quit_action", (0, 1))
@pytest.mark.parametrize("good_action", (0, 1))
def test_all_label_assignments_have_exact_normalized_distributions(
    quit_action: int, good_action: int
) -> None:
    task = TaskSpec(quit_action=quit_action, good_action=good_action)
    trained = training_distribution(4, task)
    joint = train_and_evaluate(4, task)

    assert sum(trained.values()) == 1
    assert sum(joint.values()) == 1
    assert expected_return(joint) == Fraction(1585, 1024)


def test_disabled_learning_keeps_zero_q_table_for_any_horizon() -> None:
    for episodes in (0, 1, 2, 8):
        assert training_distribution(episodes, learning_enabled=False) == {
            (0, 0, 0, 0): Fraction(1)
        }
        joint = train_and_evaluate(episodes, learning_enabled=False)
        assert expected_return(joint) == Fraction(5, 4)


def test_disabling_bootstrap_changes_nonterminal_target() -> None:
    with_bootstrap = training_distribution(2)
    without_bootstrap = training_distribution(2, bootstrap_enabled=False)
    assert with_bootstrap != without_bootstrap
    without_bootstrap_joint = train_and_evaluate(16, bootstrap_enabled=False)
    assert expected_return(without_bootstrap_joint) < Fraction(11, 10)


def test_reference_does_not_call_environment_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_transition(*args: object, **kwargs: object) -> None:
        raise AssertionError("reference must calculate transitions independently")

    monkeypatch.setattr(environment, "transition", unexpected_transition)
    task = TaskSpec()
    assert sum(training_distribution(2, task).values()) == 1
    assert sum(train_and_evaluate(2, task).values()) == 1


def test_return_distribution_aggregates_joint_outcomes() -> None:
    joint = train_and_evaluate(0)
    aggregated = return_distribution(joint)
    assert aggregated == {
        ((0, 0, 0, 0), 0): Fraction(1, 4),
        ((0, 0, 0, 0), 1): Fraction(1, 2),
        ((0, 0, 0, 0), 3): Fraction(1, 4),
    }


def test_evidence_summary_is_json_serializable_and_exact() -> None:
    summary = evidence_summary((0, 1, 2))
    json.dumps(summary)
    assert [row["episodes"] for row in summary["rows"]] == [0, 1, 2]
    assert summary["rows"][0]["expected_evaluation_return"] == "5/4"


@pytest.mark.parametrize("episodes", (-1, True, 1.5))
def test_invalid_episode_counts_are_rejected(episodes: object) -> None:
    with pytest.raises(ValueError):
        training_distribution(episodes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "q_table",
    (
        (0, 0, 0),
        (0, 0, 0, 4),
        (0, 0, 0, -1),
        (0, 0, False, 0),
    ),
)
def test_invalid_q_tables_are_rejected(q_table: tuple[object, ...]) -> None:
    with pytest.raises(ValueError):
        evaluation_distribution(q_table)  # type: ignore[arg-type]
