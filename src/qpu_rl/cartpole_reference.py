"""Independent classical reference for the resident CartPole experiment.

This module derives the finite transition map from the declared Euler model. It
does not import the circuit environment or circuit learner. Exact probability
functions use rational action probabilities for small cases. Seeded Monte Carlo
functions support longer training runs.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from itertools import product
from statistics import fmean, stdev

type StateCode = tuple[int, int, int, int]
type ContinuousState = tuple[float, float, float, float]
type QTable = tuple[int, ...]
type Probability = Fraction

_COORDINATE_NAMES = ("position", "velocity", "angle", "angular_velocity")
_CENTRAL_CODES = (1, 2)
_INITIAL_Q: QTable = (0,) * 32
_DEFAULT_EXACT_MAX_ITEMS = 100_000


@dataclass(frozen=True)
class CartPoleConfig:
    """Numerical settings for the finite CartPole transition map.

    The grid values are representative points. Quantization selects the nearest
    representative and selects the lower code at an exact tie.
    """

    position_grid: tuple[float, float, float, float] = (-2.0, -0.05, 0.05, 2.0)
    velocity_grid: tuple[float, float, float, float] = (-1.4, -0.1, 0.1, 1.4)
    angle_grid: tuple[float, float, float, float] = (-0.18, -0.005, 0.005, 0.18)
    angular_velocity_grid: tuple[float, float, float, float] = (
        -1.0,
        -0.025,
        0.025,
        1.0,
    )
    cart_mass: float = 1.0
    pole_mass: float = 0.1
    half_length: float = 0.5
    gravity: float = 9.8
    force_magnitude: float = 10.0
    substep_duration: float = 0.02
    substeps_per_action: int = 5
    position_threshold: float = 2.4
    angle_threshold: float = math.radians(12.0)

    def __post_init__(self) -> None:
        """Validate the physical constants and the ordered grids."""
        for name in (
            "position_grid",
            "velocity_grid",
            "angle_grid",
            "angular_velocity_grid",
        ):
            grid = getattr(self, name)
            if len(grid) != 4 or any(not math.isfinite(value) for value in grid):
                raise ValueError(f"{name} must contain four finite values")
            if tuple(sorted(grid)) != grid or len(set(grid)) != 4:
                raise ValueError(f"{name} must be strictly increasing")
        positive_values = (
            self.cart_mass,
            self.pole_mass,
            self.half_length,
            self.gravity,
            self.force_magnitude,
            self.substep_duration,
            self.position_threshold,
            self.angle_threshold,
        )
        if any(not math.isfinite(value) or value <= 0 for value in positive_values):
            raise ValueError("physical constants and thresholds must be positive")
        if (
            isinstance(self.substeps_per_action, bool)
            or not isinstance(self.substeps_per_action, int)
            or self.substeps_per_action <= 0
        ):
            raise ValueError("substeps_per_action must be a positive integer")

    @property
    def action_hold_interval(self) -> float:
        """Return the duration for which the force is held constant."""
        return self.substep_duration * self.substeps_per_action

    @property
    def grids(self) -> tuple[tuple[float, float, float, float], ...]:
        """Return coordinate grids in register order."""
        return (
            self.position_grid,
            self.velocity_grid,
            self.angle_grid,
            self.angular_velocity_grid,
        )


DEFAULT_CONFIG = CartPoleConfig()


@dataclass(frozen=True, order=True)
class EpisodeOutcome:
    """An episode's discrete trajectory and stopping condition."""

    states: tuple[StateCode, ...]
    actions: tuple[int, ...]
    rewards: tuple[int, ...]
    physical_failure: bool
    time_limit: bool

    @property
    def total_reward(self) -> int:
        """Return the sum of active-step rewards."""
        return sum(self.rewards)

    @property
    def steps(self) -> int:
        """Return the number of active transitions."""
        return len(self.actions)


@dataclass(frozen=True)
class ContinuousEpisodeOutcome:
    """Continuous-model evaluation trajectory for an extracted policy."""

    states: tuple[ContinuousState, ...]
    actions: tuple[int, ...]
    rewards: tuple[int, ...]
    physical_failure: bool
    time_limit: bool

    @property
    def total_reward(self) -> int:
        """Return the sum of active-step rewards."""
        return sum(self.rewards)

    @property
    def steps(self) -> int:
        """Return the number of active transitions."""
        return len(self.actions)


def validate_state(state: Sequence[int]) -> StateCode:
    """Validate and normalize four 2-bit coordinate codes."""
    if isinstance(state, (str, bytes)) or len(state) != 4:
        raise ValueError("state must contain four coordinate codes")
    normalized: list[int] = []
    for name, value in zip(_COORDINATE_NAMES, state, strict=True):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} code must be an integer")
        if value not in range(4):
            raise ValueError(f"{name} code must be between zero and three")
        normalized.append(value)
    return tuple(normalized)  # type: ignore[return-value]


def continuous_state_from_code(
    state: Sequence[int], config: CartPoleConfig = DEFAULT_CONFIG
) -> ContinuousState:
    """Decode each 2-bit coordinate as its declared grid representative."""
    codes = validate_state(state)
    return tuple(grid[code] for grid, code in zip(config.grids, codes, strict=True))  # type: ignore[return-value]


def quantize_state(
    state: Sequence[float], config: CartPoleConfig = DEFAULT_CONFIG
) -> StateCode:
    """Map a continuous state to its nearest grid codes.

    Ties select the lower code. Inputs may be outside the grid range; they map
    to the nearest endpoint.
    """
    if isinstance(state, (str, bytes)) or len(state) != 4:
        raise ValueError("continuous state must contain four coordinates")
    values = tuple(float(value) for value in state)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("continuous state values must be finite")

    def nearest_code(grid: tuple[float, float, float, float], value: float) -> int:
        for lower_code in range(3):
            midpoint = (grid[lower_code] + grid[lower_code + 1]) / 2
            if value <= midpoint:
                return lower_code
        return 3

    codes = tuple(
        nearest_code(grid, value)
        for grid, value in zip(config.grids, values, strict=True)
    )
    return codes  # type: ignore[return-value]


def abstract_observation(state: Sequence[int]) -> int:
    """Return the four-bit address from coordinate most-significant bits.

    Address bit zero is the position sign, followed by velocity, angle, and
    angular velocity. Each source code uses its ordinary two-bit binary form.
    """
    codes = validate_state(state)
    return sum(((code >> 1) & 1) << index for index, code in enumerate(codes))


def continuous_macro_step(
    state: Sequence[float],
    action: int,
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> tuple[ContinuousState, bool]:
    """Advance one held-action interval with explicit Euler substeps.

    The position and angle use the old velocities in each substep. The updated
    velocities use accelerations from the old state. A physical failure is
    detected after each substep using the declared position and angle limits.
    """
    _validate_action(action)
    if isinstance(state, (str, bytes)) or len(state) != 4:
        raise ValueError("continuous state must contain four coordinates")
    x, x_velocity, theta, theta_velocity = (float(value) for value in state)
    if not all(
        math.isfinite(value) for value in (x, x_velocity, theta, theta_velocity)
    ):
        raise ValueError("continuous state values must be finite")

    force = config.force_magnitude if action == 1 else -config.force_magnitude
    total_mass = config.cart_mass + config.pole_mass
    pole_mass_length = config.pole_mass * config.half_length
    for _ in range(config.substeps_per_action):
        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        temp = (force + pole_mass_length * theta_velocity**2 * sin_theta) / total_mass
        theta_acceleration = (config.gravity * sin_theta - cos_theta * temp) / (
            config.half_length
            * (4.0 / 3.0 - config.pole_mass * cos_theta**2 / total_mass)
        )
        x_acceleration = (
            temp - pole_mass_length * theta_acceleration * cos_theta / total_mass
        )

        # This is explicit Euler: position uses the old velocity.
        x += config.substep_duration * x_velocity
        theta += config.substep_duration * theta_velocity
        x_velocity += config.substep_duration * x_acceleration
        theta_velocity += config.substep_duration * theta_acceleration
        if abs(x) > config.position_threshold or abs(theta) > config.angle_threshold:
            return (x, x_velocity, theta, theta_velocity), True
    return (x, x_velocity, theta, theta_velocity), False


def transition(
    state: Sequence[int],
    done: bool,
    action: int,
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> tuple[StateCode, bool, int]:
    """Return the independent finite-state transition, done flag, and reward."""
    codes = validate_state(state)
    _validate_boolean("done", done)
    _validate_action(action)
    if done:
        return codes, True, 0
    next_continuous, next_done = continuous_macro_step(
        continuous_state_from_code(codes, config), action, config
    )
    return quantize_state(next_continuous, config), next_done, 1


def initial_state_codes(split: str = "train") -> tuple[StateCode, ...]:
    """Return the declared finite set of initial states for a split.

    The primary training split fixes position code 1. The held-out evaluation
    split fixes position code 2. The other coordinates vary independently over
    central codes 1 and 2. ``uniform_all`` returns all 16 central combinations
    for diagnostic runs. ``eval`` and ``evaluation`` name the same held-out set.
    """
    if split not in ("train", "eval", "evaluation", "uniform_all"):
        raise ValueError("split must be 'train', 'eval', or 'uniform_all'")
    if split == "uniform_all":
        starts = tuple(product(_CENTRAL_CODES, repeat=4))
        return tuple(sorted(starts, key=encode_state))  # type: ignore[arg-type,return-value]
    position_code = 1 if split == "train" else 2
    starts = tuple(
        (position_code, velocity, angle, angular_velocity)
        for velocity, angle, angular_velocity in product(_CENTRAL_CODES, repeat=3)
    )
    return tuple(sorted(starts, key=encode_state))


def encode_state(state: Sequence[int]) -> int:
    """Return the 8-bit integer for little-endian 2-bit coordinate chunks."""
    codes = validate_state(state)
    return sum(code << (2 * index) for index, code in enumerate(codes))


def training_starts() -> tuple[StateCode, ...]:
    """Return the eight primary training starts in encoded-state order."""
    return initial_state_codes("train")


def evaluation_starts() -> tuple[StateCode, ...]:
    """Return the eight held-out evaluation starts in encoded-state order."""
    return initial_state_codes("evaluation")


def observation(state: Sequence[int]) -> int:
    """Return the four-bit policy address for a finite environment state."""
    return abstract_observation(state)


def initial_state_distribution(split: str = "train") -> dict[StateCode, Probability]:
    """Return an exact uniform distribution over a declared start split."""
    starts = initial_state_codes(split)
    probability = Fraction(1, len(starts))
    return {state: probability for state in starts}


def _validate_q_table(q_values: Sequence[int]) -> QTable:
    if isinstance(q_values, (str, bytes)) or len(q_values) != 32:
        raise ValueError("q_values must contain 32 unsigned 3-bit entries")
    normalized: list[int] = []
    for value in q_values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Q values must be integers")
        if not 0 <= value <= 7:
            raise ValueError("Q values must be between zero and seven")
        normalized.append(value)
    return tuple(normalized)


def _validate_observation(observation: int) -> None:
    if isinstance(observation, bool) or not isinstance(observation, int):
        raise TypeError("observation must be an integer")
    if observation not in range(16):
        raise ValueError("observation must be between zero and fifteen")


def _validate_action(action: int) -> None:
    if isinstance(action, bool) or not isinstance(action, int):
        raise TypeError("action must be an integer")
    if action not in (0, 1):
        raise ValueError("action must be zero or one")


def _validate_boolean(name: str, value: bool) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")


def _validate_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise TypeError("horizon must be an integer")
    if horizon <= 0:
        raise ValueError("horizon must be positive")


def action_probabilities(
    q_values: Sequence[int],
    observation: int,
    epsilon: Fraction | float = Fraction(1, 2),
) -> tuple[Probability, Probability]:
    """Return exact epsilon-greedy action probabilities.

    The random branch selects either binary action uniformly. The greedy branch
    selects uniformly among the maximum-valued actions.
    """
    q_table = _validate_q_table(q_values)
    _validate_observation(observation)
    epsilon_value = _as_probability(epsilon, "epsilon")
    if not 0 <= epsilon_value <= 1:
        raise ValueError("epsilon must be between zero and one")
    action_values = q_table[2 * observation : 2 * observation + 2]
    best_value = max(action_values)
    greedy_actions = tuple(
        action for action, value in enumerate(action_values) if value == best_value
    )
    probabilities = [epsilon_value / 2, epsilon_value / 2]
    greedy_mass = (1 - epsilon_value) / len(greedy_actions)
    for action in greedy_actions:
        probabilities[action] += greedy_mass
    return probabilities[0], probabilities[1]


def _as_probability(value: Fraction | float, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, float, int)):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return Fraction(str(value))
    return Fraction(value)


def sample_action(
    q_values: Sequence[int],
    observation: int,
    rng: random.Random,
    epsilon: Fraction | float = Fraction(1, 2),
) -> int:
    """Sample one epsilon-greedy action from an explicit random generator."""
    probabilities = action_probabilities(q_values, observation, epsilon)
    draw = rng.random()
    return 0 if draw < float(probabilities[0]) else 1


def update_q_table(
    q_values: Sequence[int],
    observation: int,
    action: int,
    reward: int,
    next_observation: int,
    next_done: bool,
    old_done: bool = False,
    learning_enabled: bool = True,
) -> QTable:
    """Apply the resident learner's saturating integer Q update independently."""
    q_table = _validate_q_table(q_values)
    _validate_observation(observation)
    _validate_observation(next_observation)
    _validate_action(action)
    if isinstance(reward, bool) or not isinstance(reward, int) or reward not in (0, 1):
        raise ValueError("reward must be zero or one")
    _validate_boolean("next_done", next_done)
    _validate_boolean("old_done", old_done)
    _validate_boolean("learning_enabled", learning_enabled)
    if old_done or not learning_enabled:
        return q_table
    target = reward
    if not next_done:
        next_values = q_table[2 * next_observation : 2 * next_observation + 2]
        target = min(7, reward + max(next_values))
    updated = list(q_table)
    updated[2 * observation + action] = target
    return tuple(updated)


def _check_starts(
    starts: Sequence[Sequence[int]], expected: int | None = None
) -> tuple[StateCode, ...]:
    if isinstance(starts, (str, bytes)):
        raise TypeError("starts must be a sequence of four-code states")
    normalized = tuple(validate_state(start) for start in starts)
    if not normalized:
        raise ValueError("starts must not be empty")
    if expected is not None and len(normalized) != expected:
        raise ValueError("one explicit start state is required for each episode")
    return normalized


def run_episode(
    q_values: Sequence[int],
    initial_state: Sequence[int],
    horizon: int,
    rng: random.Random,
    *,
    training: bool,
    learning_enabled: bool = True,
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> tuple[QTable, EpisodeOutcome]:
    """Run one seeded training or greedy evaluation episode."""
    _validate_horizon(horizon)
    _validate_boolean("training", training)
    _validate_boolean("learning_enabled", learning_enabled)
    q_table = _validate_q_table(q_values)
    state = validate_state(initial_state)
    states = [state]
    actions: list[int] = []
    rewards: list[int] = []
    physical_failure = False
    time_limit = False

    for step_index in range(horizon):
        observation = abstract_observation(state)
        epsilon = Fraction(1, 2) if training else Fraction(0)
        action = sample_action(q_table, observation, rng, epsilon)
        next_state, physical_done, reward = transition(state, False, action, config)
        time_limit = not physical_done and step_index == horizon - 1
        next_done = physical_done or time_limit
        next_observation = abstract_observation(next_state)
        q_table = update_q_table(
            q_table,
            observation,
            action,
            reward,
            next_observation,
            next_done,
            learning_enabled=learning_enabled if training else False,
        )
        actions.append(action)
        rewards.append(reward)
        states.append(next_state)
        state = next_state
        if physical_done or time_limit:
            physical_failure = physical_done
            break

    return q_table, EpisodeOutcome(
        tuple(states), tuple(actions), tuple(rewards), physical_failure, time_limit
    )


def run_continuous_episode(
    q_values: Sequence[int],
    initial_state: Sequence[float],
    horizon: int,
    rng: random.Random,
    *,
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> ContinuousEpisodeOutcome:
    """Evaluate the discrete policy against unquantized continuous dynamics.

    The policy reads the quantized sign address at each macro-step. The plant
    state remains continuous between steps. This is a separate diagnostic from
    the finite transition ROM and does not update Q values.
    """
    q_table = _validate_q_table(q_values)
    _validate_horizon(horizon)
    if isinstance(initial_state, (str, bytes)) or len(initial_state) != 4:
        raise ValueError("continuous state must contain four coordinates")
    state = tuple(float(value) for value in initial_state)
    if not all(math.isfinite(value) for value in state):
        raise ValueError("continuous state values must be finite")
    current: ContinuousState = state  # type: ignore[assignment]
    states = [current]
    actions: list[int] = []
    rewards: list[int] = []
    physical_failure = False
    time_limit = False
    for step_index in range(horizon):
        policy_address = abstract_observation(quantize_state(current, config))
        action = sample_action(q_table, policy_address, rng, epsilon=Fraction(0))
        current, physical_failure = continuous_macro_step(current, action, config)
        time_limit = not physical_failure and step_index == horizon - 1
        actions.append(action)
        rewards.append(1)
        states.append(current)
        if physical_failure or time_limit:
            break
    return ContinuousEpisodeOutcome(
        tuple(states), tuple(actions), tuple(rewards), physical_failure, time_limit
    )


@lru_cache(maxsize=256)
def _exact_training_episode(
    q_values: QTable,
    initial_state: StateCode,
    horizon: int,
    learning_enabled: bool,
    config: CartPoleConfig,
) -> tuple[tuple[QTable, Probability], ...]:
    """Propagate one deterministic-start training episode exactly."""
    frontier: dict[tuple[QTable, StateCode], Probability] = {
        (q_values, initial_state): Fraction(1)
    }
    completed: defaultdict[QTable, Probability] = defaultdict(Fraction)
    for step_index in range(horizon):
        next_frontier: defaultdict[tuple[QTable, StateCode], Probability] = defaultdict(
            Fraction
        )
        for (current_q, state), state_probability in frontier.items():
            observation = abstract_observation(state)
            for action, action_probability in enumerate(
                action_probabilities(current_q, observation)
            ):
                if not action_probability:
                    continue
                next_state, physical_done, reward = transition(
                    state, False, action, config
                )
                time_limit = step_index == horizon - 1
                next_done = physical_done or time_limit
                next_q = update_q_table(
                    current_q,
                    observation,
                    action,
                    reward,
                    abstract_observation(next_state),
                    next_done,
                    learning_enabled=learning_enabled,
                )
                path_probability = state_probability * action_probability
                if next_done:
                    completed[next_q] += path_probability
                else:
                    next_frontier[(next_q, next_state)] += path_probability
        frontier = dict(next_frontier)
    return tuple(sorted(completed.items()))


def exact_training_distribution(
    episodes: int,
    *,
    training_starts: Sequence[Sequence[int]] | None = None,
    start_split: str = "train",
    horizon: int = 6,
    learning_enabled: bool = True,
    config: CartPoleConfig = DEFAULT_CONFIG,
    max_tables: int = _DEFAULT_EXACT_MAX_ITEMS,
) -> dict[QTable, Probability]:
    """Return the exact distribution over Q tables after a small training run.

    If ``training_starts`` is omitted, each episode start is drawn independently
    and uniformly from ``start_split``. This models the declared coin mixture.
    Pass one explicit start per episode for a fixed schedule. Exact support can
    grow quickly; ``max_tables`` bounds the number of distinct Q tables.
    """
    _validate_count("episodes", episodes, allow_zero=True)
    _validate_count("max_tables", max_tables, allow_zero=False)
    _validate_horizon(horizon)
    _validate_boolean("learning_enabled", learning_enabled)
    if training_starts is None:
        start_distribution = initial_state_distribution(start_split)
        fixed_starts = None
    elif episodes == 0:
        if len(training_starts) != 0:
            raise ValueError("training_starts must be empty when episodes is zero")
        fixed_starts = ()
        start_distribution = {}
    else:
        fixed_starts = _check_starts(training_starts, expected=episodes)
        start_distribution = {}

    distribution: dict[QTable, Probability] = {_INITIAL_Q: Fraction(1)}
    for episode_index in range(episodes):
        starts = (
            {fixed_starts[episode_index]: Fraction(1)}
            if fixed_starts is not None
            else start_distribution
        )
        next_distribution: defaultdict[QTable, Probability] = defaultdict(Fraction)
        for q_values, q_probability in distribution.items():
            for initial_state, start_probability in starts.items():
                episode_distribution = _exact_training_episode(
                    q_values,
                    initial_state,
                    horizon,
                    learning_enabled,
                    config,
                )
                for next_q, episode_probability in episode_distribution:
                    next_distribution[next_q] += (
                        q_probability * start_probability * episode_probability
                    )
        if len(next_distribution) > max_tables:
            raise ValueError(
                "exact Q-table support exceeded max_tables; use fewer episodes or "
                "seeded Monte Carlo"
            )
        distribution = dict(next_distribution)
    return dict(sorted(distribution.items()))


def _validate_count(name: str, value: int, *, allow_zero: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < (0 if allow_zero else 1):
        qualifier = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {qualifier}")


def exact_evaluation_distribution(
    q_values: Sequence[int],
    initial_state: Sequence[int],
    horizon: int = 6,
    *,
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> dict[EpisodeOutcome, Probability]:
    """Return the exact greedy-tie trajectory law for one start state."""
    q_table = _validate_q_table(q_values)
    start = validate_state(initial_state)
    _validate_horizon(horizon)

    @cache
    def visit(
        step_index: int, state: StateCode
    ) -> tuple[tuple[EpisodeOutcome, Probability], ...]:
        observation = abstract_observation(state)
        outcomes: defaultdict[EpisodeOutcome, Probability] = defaultdict(Fraction)
        for action, action_probability in enumerate(
            action_probabilities(q_table, observation, epsilon=Fraction(0))
        ):
            if not action_probability:
                continue
            next_state, physical_done, reward = transition(state, False, action, config)
            time_limit = not physical_done and step_index == horizon - 1
            if physical_done or time_limit:
                outcome = EpisodeOutcome(
                    (state, next_state),
                    (action,),
                    (reward,),
                    physical_done,
                    time_limit,
                )
                outcomes[outcome] += action_probability
                continue
            for suffix, suffix_probability in visit(step_index + 1, next_state):
                outcome = EpisodeOutcome(
                    (state,) + suffix.states,
                    (action,) + suffix.actions,
                    (reward,) + suffix.rewards,
                    suffix.physical_failure,
                    suffix.time_limit,
                )
                outcomes[outcome] += action_probability * suffix_probability
        return tuple(outcomes.items())

    return dict(sorted(visit(0, start)))


def exact_train_evaluate_distribution(
    episodes: int,
    *,
    training_starts: Sequence[Sequence[int]] | None = None,
    start_split: str = "train",
    evaluation_starts: Sequence[Sequence[int]] | None = None,
    horizon: int = 6,
    learning_enabled: bool = True,
    config: CartPoleConfig = DEFAULT_CONFIG,
    max_outcomes: int = _DEFAULT_EXACT_MAX_ITEMS,
) -> dict[tuple[QTable, tuple[EpisodeOutcome, ...]], Probability]:
    """Return a small-case exact law for final Q and held-out trajectories.

    ``evaluation_starts`` defaults to the first held-out start so the function
    remains useful for exact diagnostics. Supply a short explicit list to retain
    multiple trajectories. Each held-out episode draws its own uniform tie
    choices. Full evaluation splits are better summarized with Monte Carlo.
    """
    _validate_count("max_outcomes", max_outcomes, allow_zero=False)
    if evaluation_starts is None:
        evaluation_starts = initial_state_codes("evaluation")[:1]
    eval_starts = _check_starts(evaluation_starts)
    trained = exact_training_distribution(
        episodes,
        training_starts=training_starts,
        start_split=start_split,
        horizon=horizon,
        learning_enabled=learning_enabled,
        config=config,
        max_tables=max_outcomes,
    )
    joint: dict[tuple[QTable, tuple[EpisodeOutcome, ...]], Probability] = {}
    for q_values, q_probability in trained.items():
        partial: dict[tuple[EpisodeOutcome, ...], Probability] = {(): Fraction(1)}
        for initial_state in eval_starts:
            outcomes = exact_evaluation_distribution(
                q_values, initial_state, horizon, config=config
            )
            next_partial: defaultdict[tuple[EpisodeOutcome, ...], Probability] = (
                defaultdict(Fraction)
            )
            for prefix, prefix_probability in partial.items():
                for outcome, outcome_probability in outcomes.items():
                    next_partial[prefix + (outcome,)] += (
                        prefix_probability * outcome_probability
                    )
            if len(next_partial) > max_outcomes:
                raise ValueError(
                    "exact trajectory support exceeded max_outcomes; use fewer "
                    "held-out starts or seeded Monte Carlo"
                )
            partial = dict(next_partial)
        for outcomes, outcome_probability in partial.items():
            joint[(q_values, outcomes)] = q_probability * outcome_probability
    return dict(sorted(joint.items()))


def _sample_start(split: str, rng: random.Random) -> StateCode:
    return rng.choice(initial_state_codes(split))


def _run_eval_set(
    q_values: Sequence[int],
    starts: Sequence[StateCode],
    horizon: int,
    rng: random.Random,
    *,
    random_policy: bool = False,
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> tuple[int, int, int]:
    total_reward = 0
    failures = 0
    timeouts = 0
    for initial_state in starts:
        episode_rng = random.Random(rng.getrandbits(64))
        if random_policy:
            # A zero Q table with a tie-broken greedy policy has the same law.
            q_values = _INITIAL_Q
            training = True
        else:
            training = False
        _, outcome = run_episode(
            q_values,
            initial_state,
            horizon,
            episode_rng,
            training=training,
            learning_enabled=False,
            config=config,
        )
        total_reward += outcome.total_reward
        failures += int(outcome.physical_failure)
        timeouts += int(outcome.time_limit)
    return total_reward, failures, timeouts


def _sample_statistics(values: Sequence[float]) -> dict[str, float]:
    mean = fmean(values)
    standard_error = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    half_width = 1.96 * standard_error
    return {
        "mean": mean,
        "standard_error": standard_error,
        "normal_95_interval": [mean - half_width, mean + half_width],
    }


def monte_carlo_summary(
    episode_counts: Sequence[int] = (0, 4, 8, 16, 32),
    *,
    trials: int = 500,
    seed: int = 20261105,
    horizon: int = 6,
    evaluation_starts: Sequence[Sequence[int]] | None = None,
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> dict[str, object]:
    """Compare learned, frozen, and random controls on held-out starts.

    Each Monte Carlo replicate starts with a zero Q table. Training starts are
    sampled independently and uniformly from the primary eight-code training
    split. Evaluation uses the held-out eight-code split by default. Intervals
    use 1.96 times the replicate standard error and are normal approximations.
    """
    _validate_count("trials", trials, allow_zero=False)
    _validate_count("seed", seed, allow_zero=True)
    _validate_horizon(horizon)
    counts = tuple(episode_counts)
    if not counts:
        raise ValueError("episode_counts must not be empty")
    for count in counts:
        _validate_count("episode count", count, allow_zero=True)
    if evaluation_starts is None:
        eval_starts = initial_state_codes("evaluation")
    else:
        eval_starts = _check_starts(evaluation_starts)

    report: dict[str, object] = {
        "seed": seed,
        "trials": trials,
        "horizon": horizon,
        "training_start_states": [
            list(state) for state in initial_state_codes("train")
        ],
        "evaluation_start_states": [list(state) for state in eval_starts],
        "training_start_split": "uniform over 8 states with x code 1",
        "evaluation_start_split": "held-out states with x code 2",
        "episodes": {},
    }
    by_count: dict[str, object] = {}
    for training_episodes in counts:
        condition_values: dict[str, dict[str, list[float]]] = {
            condition: {
                metric: []
                for metric in (
                    "return_per_start",
                    "failure_rate",
                    "time_limit_rate",
                )
            }
            for condition in ("learned", "frozen", "random")
        }
        paired_differences: dict[str, list[float]] = {
            metric: []
            for metric in (
                "return_per_start",
                "failure_rate",
                "time_limit_rate",
            )
        }
        for trial in range(trials):
            base_seed = seed + 1_000_003 * training_episodes + trial * 97
            q_values = _INITIAL_Q
            for training_step in range(training_episodes):
                start_rng = random.Random(base_seed + 37 * training_step + 1)
                action_rng = random.Random(base_seed + 37 * training_step + 2)
                start = _sample_start("train", start_rng)
                q_values, _ = run_episode(
                    q_values,
                    start,
                    horizon,
                    action_rng,
                    training=True,
                    learning_enabled=True,
                    config=config,
                )
            evaluation_seed = base_seed + 30_000_017
            learned_total, learned_failures, learned_timeouts = _run_eval_set(
                q_values,
                eval_starts,
                horizon,
                random.Random(evaluation_seed),
                config=config,
            )

            frozen_rng = random.Random(evaluation_seed)
            frozen_total, frozen_failures, frozen_timeouts = _run_eval_set(
                _INITIAL_Q, eval_starts, horizon, frozen_rng, config=config
            )
            random_rng = random.Random(base_seed + 20_000_033)
            random_total, random_failures, random_timeouts = _run_eval_set(
                _INITIAL_Q,
                eval_starts,
                horizon,
                random_rng,
                random_policy=True,
                config=config,
            )
            denominator = len(eval_starts)
            for condition, totals in (
                ("learned", (learned_total, learned_failures, learned_timeouts)),
                ("frozen", (frozen_total, frozen_failures, frozen_timeouts)),
                ("random", (random_total, random_failures, random_timeouts)),
            ):
                condition_values[condition]["return_per_start"].append(
                    totals[0] / denominator
                )
                condition_values[condition]["failure_rate"].append(
                    totals[1] / denominator
                )
                condition_values[condition]["time_limit_rate"].append(
                    totals[2] / denominator
                )
            paired_differences["return_per_start"].append(
                (learned_total - frozen_total) / denominator
            )
            paired_differences["failure_rate"].append(
                (learned_failures - frozen_failures) / denominator
            )
            paired_differences["time_limit_rate"].append(
                (learned_timeouts - frozen_timeouts) / denominator
            )
        by_count[str(training_episodes)] = {
            condition: {
                metric: _sample_statistics(values) for metric, values in metrics.items()
            }
            for condition, metrics in condition_values.items()
        }
        by_count[str(training_episodes)]["paired_learned_minus_frozen"] = {
            metric: _sample_statistics(values)
            for metric, values in paired_differences.items()
        }
    report["episodes"] = by_count
    return report


def simulate_experiment(
    episodes: int,
    horizon: int = 6,
    shots: int = 500,
    seed: int = 20261105,
    *,
    learning_enabled: bool = True,
    evaluation_start_states: Sequence[Sequence[int]] | None = None,
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> dict[str, object]:
    """Run a seeded classical experiment with one held-out episode per shot.

    Training starts are sampled independently from the primary eight-state
    split. If ``evaluation_start_states`` is omitted, each shot samples one
    held-out start independently. If a list is supplied, shots cycle through
    that list in order. The result includes each final Q table and trajectory,
    plus means, Monte Carlo standard errors, and normal-approximation intervals.
    """
    _validate_count("episodes", episodes, allow_zero=True)
    _validate_count("shots", shots, allow_zero=False)
    _validate_count("seed", seed, allow_zero=True)
    _validate_horizon(horizon)
    _validate_boolean("learning_enabled", learning_enabled)
    eval_starts = (
        None
        if evaluation_start_states is None
        else _check_starts(evaluation_start_states)
    )

    shot_rows: list[dict[str, object]] = []
    returns: list[float] = []
    failures: list[float] = []
    timeouts: list[float] = []
    for shot in range(shots):
        q_values = _INITIAL_Q
        shot_seed = seed + 100_003 * shot
        for training_step in range(episodes):
            start_rng = random.Random(shot_seed + 37 * training_step + 1)
            action_rng = random.Random(shot_seed + 37 * training_step + 2)
            start = _sample_start("train", start_rng)
            q_values, _ = run_episode(
                q_values,
                start,
                horizon,
                action_rng,
                training=True,
                learning_enabled=learning_enabled,
                config=config,
            )
        eval_start_rng = random.Random(shot_seed + 700_001)
        eval_rng = random.Random(shot_seed + 700_002)
        eval_start = (
            _sample_start("evaluation", eval_start_rng)
            if eval_starts is None
            else eval_starts[shot % len(eval_starts)]
        )
        _, outcome = run_episode(
            q_values,
            eval_start,
            horizon,
            eval_rng,
            training=False,
            learning_enabled=False,
            config=config,
        )
        returns.append(float(outcome.total_reward))
        failures.append(float(outcome.physical_failure))
        timeouts.append(float(outcome.time_limit))
        shot_rows.append(
            {
                "shot": shot,
                "evaluation_start": list(eval_start),
                "q_values": list(q_values),
                "states": [list(state) for state in outcome.states],
                "actions": list(outcome.actions),
                "rewards": list(outcome.rewards),
                "total_reward": outcome.total_reward,
                "physical_failure": outcome.physical_failure,
                "time_limit": outcome.time_limit,
            }
        )
    return {
        "episodes": episodes,
        "horizon": horizon,
        "shots": shots,
        "seed": seed,
        "learning_enabled": learning_enabled,
        "training_start_states": [list(state) for state in training_starts()],
        "evaluation_start_states": (
            [list(state) for state in evaluation_starts()]
            if eval_starts is None
            else [list(state) for state in eval_starts]
        ),
        "evaluation_start_mode": (
            "one held-out start sampled per shot"
            if eval_starts is None
            else "cycle through declared held-out starts"
        ),
        "summary": {
            "total_reward_per_episode": _sample_statistics(returns),
            "physical_failure_rate": _sample_statistics(failures),
            "time_limit_rate": _sample_statistics(timeouts),
        },
        "shot_results": shot_rows,
    }


def transition_grid_summary(
    config: CartPoleConfig = DEFAULT_CONFIG,
) -> dict[str, object]:
    """Summarize the full 256-state, two-action finite transition grid."""
    states = tuple(product(range(4), repeat=4))
    action_changes = 0
    physical_failures = [0, 0]
    distinct_next_states: set[StateCode] = set()
    for state_tuple in states:
        state = validate_state(state_tuple)
        action_results = []
        for action in (0, 1):
            next_state, done, reward = transition(state, False, action, config)
            action_results.append((next_state, done, reward))
            distinct_next_states.add(next_state)
            physical_failures[action] += int(done)
        action_changes += int(action_results[0] != action_results[1])
    return {
        "state_count": len(states),
        "action_count": 2,
        "distinct_next_state_count": len(distinct_next_states),
        "action_sensitive_state_count": action_changes,
        "physical_failures_by_action": physical_failures,
        "training_start_count": len(initial_state_codes("train")),
        "evaluation_start_count": len(initial_state_codes("evaluation")),
    }


def json_safe_exact_distribution(
    distribution: Mapping[object, Fraction],
) -> list[dict[str, object]]:
    """Convert exact probabilities and tuple keys into a simple JSON-safe list.

    Values are stringified with :class:`Fraction` so no precision is lost.
    This helper is intended for small exact distributions.
    """
    rows = []
    for outcome, probability in distribution.items():
        rows.append({"outcome": repr(outcome), "probability": str(probability)})
    return rows
