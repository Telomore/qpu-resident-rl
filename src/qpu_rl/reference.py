"""Exact classical reference for the two-step QPU-resident RL task.

This module is intentionally independent of the environment transition helper and
of all circuit code. It enumerates the finite policy choices with rational
probabilities, so its results can serve as an exact ideal reference.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .environment import TaskSpec

QTable = tuple[int, int, int, int]
"""Four unsigned two-bit Q values in ``2 * state + action`` order."""

Probability = Fraction


@dataclass(frozen=True, order=True)
class EvaluationOutcome:
    """One greedy evaluation trajectory and its rewards.

    Attributes:
        actions: Actions taken. This has length one if the first action ends the
            episode and length two otherwise.
        rewards: Reward received at each scheduled action.
        total_reward: Sum of the rewards, in dimensionless task points.
    """

    actions: tuple[int, ...]
    rewards: tuple[int, ...]
    total_reward: int


def training_distribution(
    episodes: int,
    task: TaskSpec | None = None,
    *,
    learning_enabled: bool = True,
    bootstrap_enabled: bool = True,
) -> dict[QTable, Probability]:
    """Return the exact distribution over Q tables after training episodes.

    Every episode starts at state zero with zero done. Training chooses a uniform
    random action with probability one half. Otherwise it chooses uniformly among
    the current greedy actions. The exact distribution is propagated from the
    initial all-zero table; no sampling or floating-point probabilities are used.

    Args:
        episodes: Number of two-step episodes. Zero is valid.
        task: An environment ``TaskSpec``. ``None`` selects its default labels
            (quit action 0, good action 1). The object is read only for its two
            action-label attributes; no environment transition code is called.
        learning_enabled: If false, keep every Q value fixed at zero.
        bootstrap_enabled: If false, use reward alone as the target on the
            nonterminal first transition. Terminal updates still use reward.

    Returns:
        A mapping from four-entry Q tables to exact probabilities. Probabilities
        sum to one.

    Raises:
        ValueError: If ``episodes`` is negative or action labels are invalid.
    """
    _validate_episode_count(episodes)
    quit_action, good_action = _task_labels(task)
    distribution: dict[QTable, Probability] = {(0, 0, 0, 0): Fraction(1)}

    for _ in range(episodes):
        next_distribution: defaultdict[QTable, Probability] = defaultdict(Fraction)
        for q_table, table_probability in distribution.items():
            for first_action, first_probability in _training_policy(q_table, 0).items():
                first_reward = 1 if first_action == quit_action else 0
                first_terminates = first_action == quit_action
                after_first = _updated_table(
                    q_table,
                    state=0,
                    action=first_action,
                    reward=first_reward,
                    next_state=1,
                    terminal=first_terminates,
                    learning_enabled=learning_enabled,
                    bootstrap_enabled=bootstrap_enabled,
                )
                first_path_probability = table_probability * first_probability

                if first_terminates:
                    next_distribution[after_first] += first_path_probability
                    continue

                for second_action, second_probability in _training_policy(
                    after_first, 1
                ).items():
                    second_reward = 3 if second_action == good_action else 0
                    after_second = _updated_table(
                        after_first,
                        state=1,
                        action=second_action,
                        reward=second_reward,
                        next_state=1,
                        terminal=True,
                        learning_enabled=learning_enabled,
                        bootstrap_enabled=bootstrap_enabled,
                    )
                    next_distribution[after_second] += (
                        first_path_probability * second_probability
                    )
        distribution = dict(next_distribution)

    return dict(sorted(distribution.items()))


def evaluation_distribution(
    q_table: QTable,
    task: TaskSpec | None = None,
) -> dict[EvaluationOutcome, Probability]:
    """Return the exact trajectory distribution for one greedy evaluation.

    Evaluation uses epsilon zero and selects uniformly among tied maximum-valued
    actions. The table remains fixed for both decisions.

    Args:
        q_table: Four Q values in ``2 * state + action`` order.
        task: An environment ``TaskSpec`` or ``None`` for default action labels.

    Returns:
        A mapping from evaluation trajectories to exact probabilities.

    Raises:
        ValueError: If the Q table or action labels are invalid.
    """
    _validate_q_table(q_table)
    quit_action, good_action = _task_labels(task)
    outcomes: defaultdict[EvaluationOutcome, Probability] = defaultdict(Fraction)

    for first_action, first_probability in _greedy_policy(q_table, 0).items():
        if first_action == quit_action:
            outcome = EvaluationOutcome((first_action,), (1,), 1)
            outcomes[outcome] += first_probability
            continue

        for second_action, second_probability in _greedy_policy(q_table, 1).items():
            second_reward = 3 if second_action == good_action else 0
            outcome = EvaluationOutcome(
                (first_action, second_action),
                (0, second_reward),
                second_reward,
            )
            outcomes[outcome] += first_probability * second_probability

    return dict(sorted(outcomes.items()))


def train_and_evaluate(
    episodes: int,
    task: TaskSpec | None = None,
    *,
    learning_enabled: bool = True,
    bootstrap_enabled: bool = True,
) -> dict[tuple[QTable, EvaluationOutcome], Probability]:
    """Return the exact joint distribution over final Q and eval trajectory.

    Args:
        episodes: Number of training episodes before evaluation.
        task: An environment ``TaskSpec`` or ``None`` for default action labels.
        learning_enabled: If false, freeze the initially zero Q table.
        bootstrap_enabled: If false, remove the nonterminal bootstrap target.

    Returns:
        A mapping keyed by ``(final_q_table, evaluation_outcome)``. This joint
        distribution preserves the correlation between learned values and the
        final greedy evaluation.
    """
    trained = training_distribution(
        episodes,
        task,
        learning_enabled=learning_enabled,
        bootstrap_enabled=bootstrap_enabled,
    )
    joint: defaultdict[tuple[QTable, EvaluationOutcome], Probability] = defaultdict(
        Fraction
    )
    for q_table, q_probability in trained.items():
        outcomes = evaluation_distribution(q_table, task)
        for outcome, outcome_probability in outcomes.items():
            joint[(q_table, outcome)] += q_probability * outcome_probability
    return dict(sorted(joint.items()))


def return_distribution(
    joint_distribution: dict[tuple[QTable, EvaluationOutcome], Probability],
) -> dict[tuple[QTable, int], Probability]:
    """Aggregate a joint evaluation distribution by final table and return.

    Args:
        joint_distribution: Output from :func:`train_and_evaluate`.

    Returns:
        Exact probabilities keyed by ``(final_q_table, total_reward)``.
    """
    aggregated: defaultdict[tuple[QTable, int], Probability] = defaultdict(Fraction)
    for (q_table, outcome), probability in joint_distribution.items():
        aggregated[(q_table, outcome.total_reward)] += probability
    return dict(sorted(aggregated.items()))


def expected_return(
    joint_distribution: dict[tuple[QTable, EvaluationOutcome], Probability],
) -> Fraction:
    """Return the exact expected evaluation reward for a joint distribution."""
    return sum(
        (
            probability * outcome.total_reward
            for (_, outcome), probability in joint_distribution.items()
        ),
        start=Fraction(0),
    )


def evidence_summary(
    episode_counts: Iterable[int],
    task: TaskSpec | None = None,
    *,
    learning_enabled: bool = True,
    bootstrap_enabled: bool = True,
) -> dict[str, object]:
    """Build a JSON-serializable summary of exact training and eval evidence.

    Probabilities and the mean return are serialized as fraction strings to keep
    the exact values clear and portable.

    Args:
        episode_counts: Training horizons to summarize.
        task: An environment ``TaskSpec`` or ``None`` for default labels.
        learning_enabled: If false, keep the Q table fixed at zero.
        bootstrap_enabled: If false, disable only nonterminal bootstrapping.

    Returns:
        A dictionary suitable for JSON serialization.
    """
    rows: list[dict[str, object]] = []
    for episodes in episode_counts:
        trained = training_distribution(
            episodes,
            task,
            learning_enabled=learning_enabled,
            bootstrap_enabled=bootstrap_enabled,
        )
        joint = train_and_evaluate(
            episodes,
            task,
            learning_enabled=learning_enabled,
            bootstrap_enabled=bootstrap_enabled,
        )
        returns: defaultdict[int, Probability] = defaultdict(Fraction)
        for (_, outcome), probability in joint.items():
            returns[outcome.total_reward] += probability
        rows.append(
            {
                "episodes": episodes,
                "q_table_support_size": len(trained),
                "expected_evaluation_return": str(expected_return(joint)),
                "evaluation_return_distribution": [
                    {"return": reward, "probability": str(probability)}
                    for reward, probability in sorted(returns.items())
                ],
                "training_distribution": [
                    {"q_table": list(q_table), "probability": str(probability)}
                    for q_table, probability in trained.items()
                ],
            }
        )
    quit_action, good_action = _task_labels(task)
    return {
        "task": {"quit_action": quit_action, "good_action": good_action},
        "learning_enabled": learning_enabled,
        "bootstrap_enabled": bootstrap_enabled,
        "epsilon": "1/2",
        "rows": rows,
    }


def _task_labels(task: TaskSpec | None) -> tuple[int, int]:
    """Read and validate task action labels without using environment logic."""
    if task is not None and not isinstance(task, TaskSpec):
        raise TypeError("task must be a TaskSpec or None")
    quit_action = 0 if task is None else getattr(task, "quit_action", None)
    good_action = 1 if task is None else getattr(task, "good_action", None)
    if quit_action not in (0, 1) or good_action not in (0, 1):
        raise ValueError("task action labels must each be 0 or 1")
    return quit_action, good_action


def _validate_episode_count(episodes: int) -> None:
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 0:
        raise ValueError("episodes must be a non-negative integer")


def _validate_q_table(q_table: QTable) -> None:
    if (
        len(q_table) != 4
        or any(
            isinstance(value, bool) or not isinstance(value, int) for value in q_table
        )
        or any(value < 0 or value > 3 for value in q_table)
    ):
        raise ValueError("q_table must contain four unsigned two-bit integer values")


def _training_policy(q_table: QTable, state: int) -> dict[int, Probability]:
    """Exact epsilon-half action distribution at one state."""
    greedy = _greedy_policy(q_table, state)
    action_probabilities: dict[int, Probability] = {}
    for action in (0, 1):
        action_probabilities[action] = Fraction(1, 4) + Fraction(1, 2) * greedy.get(
            action, Fraction(0)
        )
    return action_probabilities


def _greedy_policy(q_table: QTable, state: int) -> dict[int, Probability]:
    """Exact uniform distribution among actions with the largest Q value."""
    values = q_table[2 * state : 2 * state + 2]
    best_value = max(values)
    greedy_actions = [
        action for action, value in enumerate(values) if value == best_value
    ]
    probability = Fraction(1, len(greedy_actions))
    return {action: probability for action in greedy_actions}


def _updated_table(
    q_table: QTable,
    *,
    state: int,
    action: int,
    reward: int,
    next_state: int,
    terminal: bool,
    learning_enabled: bool,
    bootstrap_enabled: bool,
) -> QTable:
    """Apply the contract's alpha=gamma=1 update to one selected entry."""
    if not learning_enabled:
        return q_table
    target = reward
    if not terminal and bootstrap_enabled:
        target += max(q_table[2 * next_state], q_table[2 * next_state + 1])
    if target > 3:
        raise ValueError("Q update exceeds the unsigned two-bit value range")
    values = list(q_table)
    values[2 * state + action] = target
    return tuple(values)  # type: ignore[return-value]
