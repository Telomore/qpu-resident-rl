"""Check the accelerated gate backend against independent CartPole laws."""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction

import pytest

from qpu_rl.basis_simulator import execute_basis_simulator
from qpu_rl.cartpole_circuit import (
    CartPoleExperiment,
    build_cartpole_circuit,
    decode_cartpole_count,
)
from qpu_rl.cartpole_reference import (
    EpisodeOutcome,
    exact_train_evaluate_distribution,
    simulate_experiment,
)


def _codes(value: int) -> tuple[int, ...]:
    return tuple((value >> (2 * i)) & 3 for i in range(4))


@pytest.mark.parametrize("episodes,horizon,frozen", [(1, 2, False), (2, 2, True)])
def test_bitpacked_cartpole_joint_matches_exact_reference(
    episodes: int, horizon: int, frozen: bool
) -> None:
    config = CartPoleExperiment(
        episodes=episodes,
        horizon=horizon,
        learning_enabled=not frozen,
        training_start=85,
        evaluation_start=86,
    )
    expected = exact_train_evaluate_distribution(
        episodes,
        training_starts=[_codes(85)] * episodes,
        evaluation_starts=[_codes(86)],
        horizon=horizon,
        learning_enabled=not frozen,
    )
    shots = 8192
    result = execute_basis_simulator(
        build_cartpole_circuit(config), shots=shots, seed=83
    )
    observed = defaultdict(int)
    for bits, count in result["counts"].items():
        decoded = decode_cartpole_count(bits, config)
        states = [_codes(decoded["initial_state"])]
        actions, rewards = [], []
        failed = False
        for step in decoded["trajectory"]:
            if failed:
                assert step["reward"] == 0
                continue
            states.append(_codes(step["next_state"]))
            actions.append(step["action"])
            rewards.append(step["reward"])
            failed = bool(step["physical_done"])
        outcome = EpisodeOutcome(
            tuple(states), tuple(actions), tuple(rewards), failed, not failed
        )
        observed[(decoded["q_values"], (outcome,))] += count
    assert set(observed) <= set(expected)
    assert sum(expected.values()) == Fraction(1)
    tolerance = math.sqrt(math.log(2 * len(expected) / 0.01) / (2 * shots))
    for key, probability in expected.items():
        assert abs(observed[key] / shots - float(probability)) <= tolerance
    assert result["sampler_submissions"] == 1
    assert result["basis_audit"]["passed"]


def test_full_training_mean_and_memory_match_independent_monte_carlo() -> None:
    config = CartPoleExperiment(episodes=4, horizon=6)
    shots = 2048
    result = execute_basis_simulator(
        build_cartpole_circuit(config), shots=shots, seed=314
    )
    reference = simulate_experiment(4, horizon=6, shots=10000, seed=2718)
    returns, memory = [], []
    for bits in result["shot_memory"]:
        decoded = decode_cartpole_count(bits, config)
        returns.append(decoded["return"])
        memory.append(decoded["q_values"])
    reference_returns = [row["total_reward"] for row in reference["shot_results"]]
    reference_memory = [row["q_values"] for row in reference["shot_results"]]
    # A union bound covers return and all 32 bounded Q-value means across two
    # independent samples. It does not compare unrelated PRNG bitstreams.
    factor = math.sqrt(math.log(4 * 33 / 0.01) / 2)
    tolerance = factor * (1 / math.sqrt(shots) + 1 / math.sqrt(10000))
    assert abs(sum(returns) / shots - sum(reference_returns) / 10000) <= 6 * tolerance
    for entry in range(32):
        mean = sum(q[entry] for q in memory) / shots
        expected = sum(q[entry] for q in reference_memory) / 10000
        assert abs(mean - expected) <= 7 * tolerance
