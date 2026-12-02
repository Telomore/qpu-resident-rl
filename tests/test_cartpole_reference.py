"""Tests for the independent finite CartPole reference."""

from __future__ import annotations

import json
import random
from fractions import Fraction
from itertools import product

import pytest

from qpu_rl.cartpole_reference import (
    DEFAULT_CONFIG,
    abstract_observation,
    action_probabilities,
    continuous_macro_step,
    continuous_state_from_code,
    encode_state,
    evaluation_starts,
    exact_evaluation_distribution,
    exact_train_evaluate_distribution,
    exact_training_distribution,
    initial_state_codes,
    initial_state_distribution,
    monte_carlo_summary,
    observation,
    quantize_state,
    run_continuous_episode,
    run_episode,
    simulate_experiment,
    training_starts,
    transition,
    transition_grid_summary,
    update_q_table,
)


def test_declared_grid_and_coordinate_round_trip() -> None:
    assert DEFAULT_CONFIG.position_grid == (-2.0, -0.05, 0.05, 2.0)
    assert DEFAULT_CONFIG.velocity_grid == (-1.4, -0.1, 0.1, 1.4)
    assert DEFAULT_CONFIG.angle_grid == (-0.18, -0.005, 0.005, 0.18)
    assert DEFAULT_CONFIG.angular_velocity_grid == (-1.0, -0.025, 0.025, 1.0)
    assert DEFAULT_CONFIG.action_hold_interval == pytest.approx(0.1)

    for state in product(range(4), repeat=4):
        continuous = continuous_state_from_code(state)
        assert quantize_state(continuous) == state


def test_nearest_center_rounding_selects_lower_code_at_ties() -> None:
    ties = tuple((grid[0] + grid[1]) / 2 for grid in DEFAULT_CONFIG.grids)
    assert quantize_state(ties) == (0, 0, 0, 0)
    assert quantize_state((0.0, 0.0, 0.0, 0.0)) == (1, 1, 1, 1)
    assert quantize_state((3.0, 2.0, 0.5, 2.0)) == (3, 3, 3, 3)


def test_policy_observation_uses_coordinate_most_significant_bits() -> None:
    state = (1, 2, 1, 2)
    assert abstract_observation(state) == 0b1010
    assert observation(state) == 0b1010
    assert abstract_observation((2, 1, 2, 1)) == 0b0101


def test_training_and_evaluation_start_splits_are_sorted_and_disjoint() -> None:
    training = training_starts()
    held_out = evaluation_starts()
    assert len(training) == len(held_out) == 8
    assert training == tuple(sorted(training, key=encode_state))
    assert held_out == tuple(sorted(held_out, key=encode_state))
    assert {state[0] for state in training} == {1}
    assert {state[0] for state in held_out} == {2}
    assert set(training).isdisjoint(held_out)
    assert len(initial_state_codes("uniform_all")) == 16
    assert tuple(map(encode_state, training)) == (85, 89, 101, 105, 149, 153, 165, 169)
    assert tuple(map(encode_state, initial_state_codes("eval"))) == (
        86,
        90,
        102,
        106,
        150,
        154,
        166,
        170,
    )
    assert set(initial_state_distribution("train").values()) == {Fraction(1, 8)}
    assert sum(initial_state_distribution("evaluation").values()) == 1


def test_euler_macro_step_uses_action_sign_and_remains_finite() -> None:
    left, left_failed = continuous_macro_step((0.0, 0.0, 0.0, 0.0), action=0)
    right, right_failed = continuous_macro_step((0.0, 0.0, 0.0, 0.0), action=1)
    assert left[0] < 0.0 < right[0]
    assert left[1] < 0.0 < right[1]
    assert left[2] > 0.0 > right[2]
    assert not left_failed and not right_failed


def test_active_transition_rewards_failure_and_terminal_state_is_absorbing() -> None:
    next_state, next_done, reward = transition((3, 3, 3, 3), False, 1)
    assert next_done is True
    assert reward == 1
    assert all(code in range(4) for code in next_state)

    terminal_state = (2, 0, 3, 1)
    assert transition(terminal_state, True, 0) == (terminal_state, True, 0)
    assert transition(terminal_state, True, 1) == (terminal_state, True, 0)


def test_transition_grid_is_action_sensitive_and_exhaustive() -> None:
    summary = transition_grid_summary()
    assert summary["state_count"] == 256
    assert summary["action_count"] == 2
    assert summary["action_sensitive_state_count"] > 0
    assert summary["distinct_next_state_count"] > 1
    assert summary["training_start_count"] == 8
    assert summary["evaluation_start_count"] == 8

    for state in product(range(4), repeat=4):
        for action in (0, 1):
            next_state, done, reward = transition(state, False, action)
            assert len(next_state) == 4
            assert all(code in range(4) for code in next_state)
            assert isinstance(done, bool)
            assert reward == 1


def test_action_probabilities_match_epsilon_greedy_and_uniform_ties() -> None:
    q_values = [0] * 32
    assert action_probabilities(q_values, observation=0) == (
        Fraction(1, 2),
        Fraction(1, 2),
    )
    q_values[0] = 4
    assert action_probabilities(q_values, observation=0) == (
        Fraction(3, 4),
        Fraction(1, 4),
    )
    assert action_probabilities(q_values, observation=0, epsilon=0) == (
        Fraction(1),
        Fraction(0),
    )


def test_q_update_masks_old_done_and_saturates_bootstrap_target() -> None:
    q_values = [0] * 32
    q_values[2 * 3] = 7
    terminal = update_q_table(q_values, 1, 0, 1, 3, True)
    assert terminal[2] == 1
    assert terminal[6] == 7

    bootstrapped = update_q_table(q_values, 1, 1, 1, 3, False)
    assert bootstrapped[3] == 7
    assert bootstrapped[6] == 7

    assert update_q_table(q_values, 1, 1, 1, 3, False, old_done=True) == tuple(q_values)
    assert update_q_table(q_values, 1, 1, 1, 3, False, learning_enabled=False) == tuple(
        q_values
    )


def test_exact_small_training_and_evaluation_distributions_normalize() -> None:
    start = (1, 1, 1, 1)
    trained = exact_training_distribution(
        1,
        training_starts=(start,),
        horizon=1,
    )
    assert len(trained) == 2
    assert set(trained.values()) == {Fraction(1, 2)}
    assert sum(trained.values()) == 1
    assert all(sum(q_values) == 1 for q_values in trained)

    eval_distribution = exact_evaluation_distribution([0] * 32, start, horizon=1)
    assert len(eval_distribution) == 2
    assert set(eval_distribution.values()) == {Fraction(1, 2)}
    assert sum(eval_distribution.values()) == 1
    assert {outcome.total_reward for outcome in eval_distribution} == {1}

    joint = exact_train_evaluate_distribution(
        0,
        evaluation_starts=(start,),
        horizon=1,
    )
    assert sum(joint.values()) == 1
    assert len(joint) == 2
    assert all(q_values == (0,) * 32 for q_values, _ in joint)


def test_seeded_episode_and_experiment_are_reproducible_and_json_safe() -> None:
    start = (1, 2, 1, 2)
    first = run_episode([0] * 32, start, 6, random.Random(124), training=True)
    second = run_episode([0] * 32, start, 6, random.Random(124), training=True)
    assert first == second

    one = simulate_experiment(episodes=2, horizon=3, shots=8, seed=321)
    two = simulate_experiment(episodes=2, horizon=3, shots=8, seed=321)
    assert one == two
    json.dumps(one)


def test_continuous_policy_evaluation_keeps_unquantized_state() -> None:
    q_values = [0] * 32
    outcome = run_continuous_episode(
        q_values,
        (0.0, 0.0, 0.0, 0.0),
        horizon=3,
        rng=random.Random(1),
    )
    assert outcome.states[0] == (0.0, 0.0, 0.0, 0.0)
    assert outcome.steps == 3
    assert outcome.time_limit is True
    assert outcome.physical_failure is False


def test_monte_carlo_summary_reports_standard_errors_and_controls() -> None:
    summary = monte_carlo_summary(
        episode_counts=(0, 1),
        trials=12,
        seed=42,
        horizon=3,
        evaluation_starts=evaluation_starts()[:2],
    )
    assert summary["trials"] == 12
    episodes = summary["episodes"]
    assert set(episodes) == {"0", "1"}
    assert set(episodes["1"]) == {
        "learned",
        "frozen",
        "random",
        "paired_learned_minus_frozen",
    }
    assert episodes["1"]["learned"]["return_per_start"]["standard_error"] >= 0
    assert (
        episodes["1"]["paired_learned_minus_frozen"]["return_per_start"][
            "standard_error"
        ]
        >= 0
    )
    json.dumps(summary)


@pytest.mark.parametrize(
    ("state", "done", "action"),
    (
        ((0, 1, 1, 1), 0, 0),
        ((0, 1, 1, 1), False, 2),
        ((0, 1, 1), False, 0),
        ((0, 1, 1, 1), False, False),
    ),
)
def test_transition_rejects_invalid_inputs(
    state: object, done: object, action: object
) -> None:
    with pytest.raises((TypeError, ValueError)):
        transition(
            state,  # type: ignore[arg-type]
            done,  # type: ignore[arg-type]
            action,  # type: ignore[arg-type]
        )


def test_initial_state_split_validation() -> None:
    with pytest.raises(ValueError, match="split"):
        initial_state_codes("unknown")
