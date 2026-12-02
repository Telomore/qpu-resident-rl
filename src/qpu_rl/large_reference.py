"""Exact reference for the factorized many-qubit policy models.

This module models one policy context at a time. It does not import circuit or
environment code. Each training probe supplies a stochastic reward whose success
probability depends on whether the context selected its correct entangler.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction

ConfidenceDistribution = dict[int, Fraction]
"""Exact probability mass over confidence states 0 through 3."""


def confidence_distribution(
    episodes: int,
    good_action: int,
    learning_enabled: bool = True,
    invert_reward: bool = False,
) -> ConfidenceDistribution:
    """Propagate the exact confidence-state distribution for one edge.

    Confidence states 0 and 1 select action zero. States 2 and 3 select action
    one. The initial state is 1. A correct action has physical probe success
    probability one. An incorrect action has success probability one quarter.
    If ``invert_reward`` is true, the learner observes the complement of the
    physical success bit.

    Args:
        episodes: Number of independent training probes for this context.
        good_action: Action label (zero or one) that applies CX.
        learning_enabled: Keep the initial confidence state when false.
        invert_reward: Feed the complement of the measured success bit to the
            confidence update. This is a negative control.

    Returns:
        A mapping from confidence states 0 through 3 to exact probabilities.
        States with zero probability are included.

    Raises:
        TypeError: If a boolean is supplied for an integer or boolean option.
        ValueError: If an episode count or action label is invalid.
    """
    _validate_episode_count(episodes)
    _validate_action(good_action)
    _validate_boolean("learning_enabled", learning_enabled)
    _validate_boolean("invert_reward", invert_reward)

    distribution: ConfidenceDistribution = {
        0: Fraction(0),
        1: Fraction(1),
        2: Fraction(0),
        3: Fraction(0),
    }
    if not learning_enabled:
        return distribution

    for _ in range(episodes):
        next_distribution: defaultdict[int, Fraction] = defaultdict(Fraction)
        for confidence, confidence_probability in distribution.items():
            selected_action = _selected_action(confidence)
            physical_success_probability = (
                Fraction(1) if selected_action == good_action else Fraction(1, 4)
            )
            reward_success_probability = (
                1 - physical_success_probability
                if invert_reward
                else physical_success_probability
            )
            failure_state, success_state = _confidence_transition(confidence)
            next_distribution[failure_state] += confidence_probability * (
                1 - reward_success_probability
            )
            next_distribution[success_state] += (
                confidence_probability * reward_success_probability
            )
        distribution = {
            confidence: next_distribution[confidence] for confidence in range(4)
        }

    return distribution


def switch_distribution(
    episodes: int,
    good_action: int,
    learning_enabled: bool = True,
    invert_reward: bool = False,
) -> dict[int, Fraction]:
    """Propagate the exact one-bit switch-policy distribution for one edge.

    The policy starts in state zero and selects the action given by that bit.
    A measured reward of zero toggles the policy bit. A reward of one keeps it
    unchanged. A correct action has probe success probability one; an incorrect
    action has probe success probability one quarter. Reward inversion
    complements the physical success bit before the update.

    Args:
        episodes: Number of independent training probes for this context.
        good_action: Action label (zero or one) that applies CX.
        learning_enabled: Keep the initial state when false.
        invert_reward: Feed the complemented probe reward to the policy.

    Returns:
        A mapping from policy bits zero and one to exact probabilities. Both
        states are included, including any with zero probability.

    Raises:
        TypeError: If an integer or boolean option has the wrong type.
        ValueError: If the episode count or action label is invalid.
    """
    _validate_episode_count(episodes)
    _validate_action(good_action)
    _validate_boolean("learning_enabled", learning_enabled)
    _validate_boolean("invert_reward", invert_reward)

    distribution = {0: Fraction(1), 1: Fraction(0)}
    if not learning_enabled:
        return distribution

    for _ in range(episodes):
        next_distribution: defaultdict[int, Fraction] = defaultdict(Fraction)
        for policy, policy_probability in distribution.items():
            physical_success_probability = (
                Fraction(1) if policy == good_action else Fraction(1, 4)
            )
            reward_success_probability = (
                1 - physical_success_probability
                if invert_reward
                else physical_success_probability
            )
            next_distribution[policy] += policy_probability * reward_success_probability
            next_distribution[1 - policy] += policy_probability * (
                1 - reward_success_probability
            )
        distribution = {policy: next_distribution[policy] for policy in range(2)}

    return distribution


def expected_metrics(
    system_qubits: int,
    episodes: int,
    good_actions: Sequence[int] | None = None,
    learning_enabled: bool = True,
    invert_reward: bool = False,
    policy_bits: int = 2,
) -> dict[str, object]:
    """Return exact, JSON-safe ideal metrics for a many-qubit run.

    The ideal model treats edge contexts as independent. It combines each
    context's policy distribution with the contract's exact assembly rule:
    the inverse-GHZ projector succeeds with probability one if every selected
    entangler is correct, and one quarter otherwise. Therefore the mean global
    fidelity is ``1/4 + 3/4 * P(all edges correct)``. This formula is specific
    to the declared CX/CZ action bank and noiseless factorized probes.

    Probabilities are encoded as fraction strings. This preserves exact values
    while keeping the returned object directly serializable with ``json.dumps``.

    Args:
        system_qubits: Number of system qubits. Must be at least two.
        episodes: Training probes per edge context.
        good_actions: Optional correct action label for each of the N-1 edges.
            The default alternates from action one: ``(i + 1) % 2``.
        learning_enabled: Keep each context at its initial policy state when false.
        invert_reward: Use the complemented physical reward bit as a negative
            control.
        policy_bits: Policy-memory width. Two bits select the saturating
            confidence process. One bit selects the switch process.

    Returns:
        A JSON-safe mapping with the global fidelity, each edge's correct-action
        probability, the probability that every edge is correct, and each edge's
        policy-state distribution. Exact probabilities are strings.

    Raises:
        TypeError: If an integer or boolean option has the wrong type.
        ValueError: If dimensions, episode count, or action labels are invalid.
    """
    _validate_system_qubits(system_qubits)
    _validate_episode_count(episodes)
    _validate_boolean("learning_enabled", learning_enabled)
    _validate_boolean("invert_reward", invert_reward)
    _validate_policy_bits(policy_bits)
    labels = _validate_good_actions(system_qubits, good_actions)

    edge_metrics: list[dict[str, object]] = []
    correct_probabilities: list[Fraction] = []
    for edge_index, good_action in enumerate(labels):
        if policy_bits == 1:
            distribution = switch_distribution(
                episodes,
                good_action,
                learning_enabled=learning_enabled,
                invert_reward=invert_reward,
            )
        else:
            distribution = confidence_distribution(
                episodes,
                good_action,
                learning_enabled=learning_enabled,
                invert_reward=invert_reward,
            )
        correct_probability = sum(
            (
                probability
                for policy_state, probability in distribution.items()
                if (
                    policy_state == good_action
                    if policy_bits == 1
                    else _selected_action(policy_state) == good_action
                )
            ),
            start=Fraction(0),
        )
        correct_probabilities.append(correct_probability)
        edge_metrics.append(
            {
                "edge": edge_index,
                "good_action": good_action,
                "correct_action_probability": str(correct_probability),
                "confidence_probabilities": {
                    str(policy_state): str(probability)
                    for policy_state, probability in distribution.items()
                },
            }
        )

    all_correct_probability = _product(correct_probabilities)
    global_fidelity = Fraction(1, 4) + Fraction(3, 4) * all_correct_probability
    return {
        "system_qubits": system_qubits,
        "episodes": episodes,
        "policy_bits": policy_bits,
        "good_actions": list(labels),
        "learning_enabled": learning_enabled,
        "invert_reward": invert_reward,
        "global_fidelity": str(global_fidelity),
        "per_edge_correct_probability": [
            str(probability) for probability in correct_probabilities
        ],
        "all_edges_correct_probability": str(all_correct_probability),
        "confidence_probabilities": edge_metrics,
    }


def _selected_action(confidence: int) -> int:
    return int(confidence >= 2)


def _confidence_transition(confidence: int) -> tuple[int, int]:
    """Return next states for reward failure and reward success, in that order."""
    transitions = ((1, 0), (2, 0), (1, 3), (2, 3))
    return transitions[confidence]


def _product(values: Sequence[Fraction]) -> Fraction:
    result = Fraction(1)
    for value in values:
        result *= value
    return result


def _validate_episode_count(episodes: int) -> None:
    if isinstance(episodes, bool) or not isinstance(episodes, int):
        raise TypeError("episodes must be an integer")
    if episodes < 0:
        raise ValueError("episodes must be nonnegative")


def _validate_action(action: int) -> None:
    if isinstance(action, bool) or not isinstance(action, int):
        raise TypeError("good_action must be an integer")
    if action not in (0, 1):
        raise ValueError("good_action must be zero or one")


def _validate_boolean(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")


def _validate_system_qubits(system_qubits: int) -> None:
    if isinstance(system_qubits, bool) or not isinstance(system_qubits, int):
        raise TypeError("system_qubits must be an integer")
    if system_qubits < 2:
        raise ValueError("system_qubits must be at least two")


def _validate_policy_bits(policy_bits: int) -> None:
    if isinstance(policy_bits, bool) or not isinstance(policy_bits, int):
        raise TypeError("policy_bits must be an integer")
    if policy_bits not in (1, 2):
        raise ValueError("policy_bits must be one or two")


def _validate_good_actions(
    system_qubits: int, good_actions: Sequence[int] | None
) -> tuple[int, ...]:
    if good_actions is None:
        return tuple((edge_index + 1) % 2 for edge_index in range(system_qubits - 1))
    if isinstance(good_actions, (str, bytes)) or not isinstance(good_actions, Sequence):
        raise TypeError("good_actions must be a sequence of binary action labels")
    if len(good_actions) != system_qubits - 1:
        raise ValueError("good_actions must contain one label for each system edge")
    for action in good_actions:
        _validate_action(action)
    return tuple(good_actions)
