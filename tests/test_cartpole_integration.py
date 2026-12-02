"""End-to-end checks for one-shot resident CartPole training and evaluation."""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from typing import Any

import pytest

from qpu_rl.cartpole_circuit import (
    Q_BITS,
    Q_VALUES,
    STATE_BITS,
    CartPoleExperiment,
    build_cartpole_circuit,
    decode_cartpole_count,
)
from qpu_rl.cartpole_reference import (
    EpisodeOutcome,
    abstract_observation,
    exact_train_evaluate_distribution,
)
from qpu_rl.cartpole_reference import (
    initial_state_codes as reference_initial_state_codes,
)
from qpu_rl.large_execution import execute_large_simulator

_SHOTS = 128
_SEED = 1729
_ALLOWED_OPERATIONS = {
    "ccx",
    "cswap",
    "cx",
    "h",
    "measure",
    "reset",
    "swap",
    "x",
}


def _state_code(packed_state: int) -> tuple[int, int, int, int]:
    """Convert the packed device state to the reference's four-code form."""
    return tuple((packed_state >> (2 * coordinate)) & 0b11 for coordinate in range(4))  # type: ignore[return-value]


def _normalize_outcome(decoded: dict[str, Any], horizon: int) -> EpisodeOutcome:
    """Remove passive absorbing log rows after physical failure.

    The reference outcome stops when physical failure occurs. The device keeps
    executing its fixed schedule, so subsequent logs must be inert rows.
    """
    initial_state = decoded["initial_state"]
    current_packed = initial_state
    states = [_state_code(initial_state)]
    actions: list[int] = []
    rewards: list[int] = []
    physical_failure = False

    trajectory = decoded["trajectory"]
    assert len(trajectory) == horizon
    for step in trajectory:
        assert step["state"] == current_packed
        if physical_failure:
            assert step["action"] == 0
            assert step["reward"] == 0
            assert step["physical_done"] == 1
            assert step["next_state"] == current_packed
            continue

        actions.append(step["action"])
        rewards.append(step["reward"])
        current_packed = step["next_state"]
        states.append(_state_code(current_packed))
        physical_failure = bool(step["physical_done"])

    return EpisodeOutcome(
        states=tuple(states),
        actions=tuple(actions),
        rewards=tuple(rewards),
        physical_failure=physical_failure,
        time_limit=not physical_failure,
    )


def _distribution_for_fixed_start(
    config: CartPoleExperiment,
) -> dict[tuple[tuple[int, ...], tuple[EpisodeOutcome, ...]], Fraction]:
    """Return the independent exact joint law for fixed encoded starts."""
    training_start = (
        _state_code(config.training_start)
        if config.training_start is not None
        else reference_initial_state_codes("train")[0]
    )
    evaluation_start = (
        _state_code(config.evaluation_start)
        if config.evaluation_start is not None
        else reference_initial_state_codes("eval")[0]
    )
    return exact_train_evaluate_distribution(
        config.episodes,
        training_starts=[training_start] * config.episodes,
        evaluation_starts=[evaluation_start],
        horizon=config.horizon,
        learning_enabled=config.learning_enabled,
    )


def _distribution_for_random_held_out_start(
    horizon: int,
) -> dict[tuple[tuple[int, ...], tuple[EpisodeOutcome, ...]], Fraction]:
    """Mix exact held-out start laws to match the circuit's eight-code coin."""
    expected: defaultdict[
        tuple[tuple[int, ...], tuple[EpisodeOutcome, ...]], Fraction
    ] = defaultdict(Fraction)
    starts = reference_initial_state_codes("eval")
    start_probability = Fraction(1, len(starts))
    for start in starts:
        one_start = exact_train_evaluate_distribution(
            0,
            training_starts=[],
            evaluation_starts=[start],
            horizon=horizon,
        )
        for joint_outcome, probability in one_start.items():
            expected[joint_outcome] += start_probability * probability
    return dict(expected)


def _joint_key(
    decoded: dict[str, Any], horizon: int
) -> tuple[tuple[int, ...], tuple[EpisodeOutcome, ...]]:
    """Pair the final Q table with the normalized held-out outcome."""
    return tuple(decoded["q_values"]), (_normalize_outcome(decoded, horizon),)


def _assert_joint_distribution(
    counts: dict[str, int],
    config: CartPoleExperiment,
    expected: dict[tuple[tuple[int, ...], tuple[EpisodeOutcome, ...]], Fraction],
    *,
    shots: int = _SHOTS,
) -> list[dict[str, Any]]:
    """Compare every exact support cell with a simultaneous 99% Hoeffding bound."""
    shot_count = sum(counts.values())
    assert shot_count == shots
    assert sum(expected.values()) == 1

    observed: defaultdict[tuple[tuple[int, ...], tuple[EpisodeOutcome, ...]], int] = (
        defaultdict(int)
    )
    decoded_counts: list[dict[str, Any]] = []
    for bitstring, frequency in counts.items():
        decoded = decode_cartpole_count(bitstring, config)
        key = _joint_key(decoded, config.horizon)
        observed[key] += frequency
        decoded_counts.append(decoded)

    unexpected = set(observed).difference(expected)
    assert not unexpected, (
        f"device produced joint outcomes outside exact support: {unexpected}"
    )

    # Union-bound Hoeffding intervals cover all exact joint outcomes at 99%.
    category_count = len(expected)
    per_category_error = math.sqrt(
        math.log(2 * category_count / 0.01) / (2 * shot_count)
    )
    for key, probability in expected.items():
        empirical = observed[key] / shot_count
        assert abs(empirical - float(probability)) <= per_category_error, (
            f"joint outcome differs beyond the finite-shot bound: "
            f"observed={empirical}, expected={probability}, "
            f"bound={per_category_error}"
        )
    return decoded_counts


def _assert_greedy_evaluation(decoded: dict[str, Any]) -> None:
    """Check each evaluation action is greedy for the measured final Q table."""
    q_values = decoded["q_values"]
    terminal_seen = False
    for step in decoded["trajectory"]:
        if terminal_seen:
            assert step["action"] == 0
            assert step["reward"] == 0
            continue
        observation = abstract_observation(_state_code(step["state"]))
        pair = q_values[2 * observation : 2 * observation + 2]
        assert pair[step["action"]] == max(pair)
        terminal_seen = bool(step["physical_done"])


def _run_simulator(
    config: CartPoleExperiment, *, shots: int = _SHOTS
) -> dict[str, int]:
    """Build and run one complete precompiled learner circuit in Aer MPS."""
    circuit = build_cartpole_circuit(config)
    result = execute_large_simulator(circuit, shots=shots, seed=_SEED)
    return result["counts"]


def test_zero_training_samples_all_eight_held_out_starts() -> None:
    """The on-device start coin matches the exact uniform eight-state mixture."""
    config = CartPoleExperiment(episodes=0, horizon=1)
    counts = _run_simulator(config)
    expected = _distribution_for_random_held_out_start(config.horizon)
    decoded_counts = _assert_joint_distribution(counts, config, expected)

    starts = {decoded["initial_state"] for decoded in decoded_counts}
    expected_starts = {
        sum(code << (2 * coordinate) for coordinate, code in enumerate(start))
        for start in reference_initial_state_codes("eval")
    }
    assert starts == expected_starts
    assert all(decoded["q_values"] == (0,) * 32 for decoded in decoded_counts)
    assert all(
        decoded["trajectory"][0]["physical_done"] == 0 for decoded in decoded_counts
    )
    assert all(decoded["survived_horizon"] for decoded in decoded_counts)
    for decoded in decoded_counts:
        _assert_greedy_evaluation(decoded)


@pytest.mark.parametrize(
    ("episodes", "horizon", "learning_enabled", "evaluation_start", "shots"),
    (
        pytest.param(1, 1, True, 85, 128, id="one-step-learning"),
        pytest.param(1, 2, True, 86, 64, id="two-step-learning"),
        pytest.param(2, 2, False, 86, 64, id="frozen-learning-two-episodes"),
    ),
)
def test_fixed_joint_distribution_matches_exact_reference(
    episodes: int,
    horizon: int,
    learning_enabled: bool,
    evaluation_start: int,
    shots: int,
) -> None:
    """Final Q and every held-out trajectory match the exact small-case law."""
    config = CartPoleExperiment(
        episodes=episodes,
        horizon=horizon,
        learning_enabled=learning_enabled,
        training_start=85,
        evaluation_start=evaluation_start,
    )
    counts = _run_simulator(config, shots=shots)
    expected = _distribution_for_fixed_start(config)
    decoded_counts = _assert_joint_distribution(counts, config, expected, shots=shots)

    for decoded in decoded_counts:
        assert decoded["initial_state"] == evaluation_start
        _assert_greedy_evaluation(decoded)

    if not learning_enabled:
        assert all(decoded["q_values"] == (0,) * 32 for decoded in decoded_counts)
    elif episodes == 1 and horizon == 1:
        # The one learned action value survives the episode reset and governs
        # evaluation at the same abstract state.
        for decoded in decoded_counts:
            q_values = decoded["q_values"]
            assert sum(value != 0 for value in q_values) == 1
            assert sorted(q_values[:2]) == [0, 1]
            assert decoded["trajectory"][0]["action"] == q_values[:2].index(1)
    else:
        assert all(any(decoded["q_values"]) for decoded in decoded_counts)


def test_failure_logs_normalize_to_reference_episode_outcome() -> None:
    """Post-failure scheduled rows are absorbing and omitted from the ref path."""
    config = CartPoleExperiment(episodes=0, horizon=2, evaluation_start=250)
    counts = _run_simulator(config)
    expected = _distribution_for_fixed_start(config)
    decoded_counts = _assert_joint_distribution(counts, config, expected)

    assert all(
        decoded["trajectory"][0]["physical_done"] == 1 for decoded in decoded_counts
    )
    for decoded in decoded_counts:
        assert len(decoded["trajectory"]) == 2
        assert decoded["trajectory"][1] == {
            "state": decoded["trajectory"][0]["next_state"],
            "action": 0,
            "reward": 0,
            "next_state": decoded["trajectory"][0]["next_state"],
            "physical_done": 1,
        }
        outcome = _normalize_outcome(decoded, horizon=2)
        assert outcome.physical_failure
        assert not outcome.time_limit
        assert len(outcome.actions) == len(outcome.rewards) == 1
        assert decoded["return"] == 1
        assert not decoded["survived_horizon"]


def test_circuit_uses_156_qubits_and_passive_classical_outputs() -> None:
    """The complete circuit stays within its register budget and gate boundary."""
    config = CartPoleExperiment(
        episodes=2,
        horizon=1,
        training_start=85,
        evaluation_start=86,
    )
    circuit = build_cartpole_circuit(config)
    register_widths = {register.name: len(register) for register in circuit.qregs}
    assert circuit.num_qubits == 156
    assert circuit.num_clbits == config.output_bits
    assert register_widths == {
        "cartpole_q": Q_VALUES * Q_BITS,
        "cartpole_state": STATE_BITS,
        "cartpole_next": STATE_BITS,
        "cartpole_flags": 4,
        "cartpole_work": 40,
    }
    assert {instruction.operation.name for instruction in circuit.data} <= (
        _ALLOWED_OPERATIONS
    )
    assert all(
        not instruction.clbits or instruction.operation.name == "measure"
        for instruction in circuit.data
    )
    assert not any(
        set(instruction.qubits).intersection(circuit.qregs[0])
        for instruction in circuit.data
        if instruction.operation.name == "reset"
    )
    assert circuit.metadata["host_training_feedback_calls"] == 0
    assert circuit.metadata["online_python_environment_steps"] == 0
    assert circuit.metadata["host_parameter_updates"] == 0


@pytest.mark.parametrize(
    ("kwargs", "exception"),
    (
        ({"episodes": -1}, ValueError),
        ({"episodes": True}, TypeError),
        ({"horizon": 0}, ValueError),
        ({"horizon": 8}, ValueError),
        ({"learning_enabled": 1}, TypeError),
        ({"training_start": 256}, ValueError),
        ({"evaluation_start": -1}, ValueError),
    ),
)
def test_experiment_config_rejects_invalid_boundaries(
    kwargs: dict[str, Any], exception: type[Exception]
) -> None:
    """The circuit configuration rejects invalid episode and state bounds."""
    with pytest.raises(exception):
        CartPoleExperiment(**kwargs)


def test_decoder_accepts_valid_zero_key_and_rejects_bad_keys() -> None:
    """The passive output parser checks widths and characters at the boundary."""
    config = CartPoleExperiment(episodes=0, horizon=1)
    decoded = decode_cartpole_count("0" * config.output_bits, config)
    assert decoded["initial_state"] == 0
    assert decoded["trajectory"] == [
        {
            "state": 0,
            "action": 0,
            "reward": 0,
            "next_state": 0,
            "physical_done": 0,
        }
    ]
    assert decoded["q_values"] == (0,) * Q_VALUES
    with pytest.raises(ValueError, match="width or character"):
        decode_cartpole_count("0" * (config.output_bits - 1), config)
    with pytest.raises(ValueError, match="width or character"):
        decode_cartpole_count("0" * (config.output_bits - 1) + "2", config)
