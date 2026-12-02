"""Gate-based tabular Q learning for a sign-aliased CartPole state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import Qubit

STATE_BITS = 4
STATE_COUNT = 1 << STATE_BITS
ACTION_COUNT = 2
VALUE_BITS = 3
QUBIT_COUNT = STATE_COUNT * ACTION_COUNT * VALUE_BITS
WORKSPACE_QUBITS = 40


@dataclass(frozen=True)
class CartPoleLearnerWorkspace:
    """Forty reusable scratch qubits for policy selection and Q updates.

    The first 24 qubits form the temporary two-bit-pair and 16-row state
    decoder. Other qubits hold comparator, policy coin, and update scratch.
    The public interface fixes the workspace at 40 qubits so callers can use
    the same circuit layout for policy and update operations.
    """

    qubits: tuple[Qubit, ...]

    def __post_init__(self) -> None:
        if len(self.qubits) != WORKSPACE_QUBITS:
            raise ValueError(
                f"CartPoleLearnerWorkspace requires exactly {WORKSPACE_QUBITS} qubits"
            )
        if len(set(self.qubits)) != WORKSPACE_QUBITS:
            raise ValueError("workspace qubits must be distinct")

    @classmethod
    def from_register(cls, register: Sequence[Qubit]) -> CartPoleLearnerWorkspace:
        """Build a workspace from a 40-qubit register."""
        qubits = tuple(register)
        if len(qubits) != WORKSPACE_QUBITS:
            raise ValueError(
                f"workspace register must contain exactly {WORKSPACE_QUBITS} qubits"
            )
        return cls(qubits)


def append_policy(
    circuit: QuantumCircuit,
    q_values: Sequence[Qubit],
    state_bits: Sequence[Qubit],
    done: Qubit,
    action: Qubit,
    workspace: CartPoleLearnerWorkspace,
    epsilon: float = 0.5,
) -> None:
    """Append epsilon-greedy action selection for one 16-state observation.

    ``state_bits`` are the coordinate sign bits in the order cart position,
    cart velocity, pole angle, and pole angular velocity. The sequence is
    little-endian: state index is ``sum(state_bits[i] * 2**i)``. In a two-bit
    coordinate register, callers pass the most-significant bit (indices
    1, 3, 5, and 7) for the four coordinates.

    Q entries are state-major then action-major. Each entry has three
    unsigned bits, least-significant bit first. There are 96 Q qubits. The
    action output must be zero on entry. It remains zero when ``done`` is one.
    Uniform random tie breaking is used in both training and evaluation.
    The 40-qubit workspace is reset at entry and exit.

    Args:
        circuit: Circuit to extend.
        q_values: The 96 Q-table qubits in state/action/bit order.
        state_bits: Four coordinate-sign qubits in least-significant-first
            state-index order.
        done: One-qubit terminal mask.
        action: Zero-initialized one-qubit action output.
        workspace: Forty scratch qubits shared with other circuit components.
        epsilon: Exploration probability. Supported values are 0 and 0.5.

    Raises:
        ValueError: If register sizes, aliases, or epsilon are invalid.
    """
    _validate_q_values(q_values)
    _validate_state_bits(state_bits)
    if epsilon not in (0.0, 0.5):
        raise ValueError("epsilon must be 0.0 (evaluation) or 0.5 (training)")
    live = [*q_values, *state_bits, done, action]
    _validate_workspace(workspace, live)
    if len(set(live)) != len(live):
        raise ValueError("Q values and policy qubits must be distinct")

    work = workspace.qubits
    _reset_workspace(circuit, workspace)
    _compute_state_flags(circuit, state_bits, work)

    explore_coin = work[35]
    choice_coin = work[36]
    if epsilon == 0.5:
        circuit.h(explore_coin)
    circuit.h(choice_coin)

    row_active = work[24]
    exploit_row = work[25]
    greater = work[26]
    equal = work[27]
    compare_scratch = work[28:35]
    random_row = work[38]
    tie_row = work[39]

    for state_value in range(STATE_COUNT):
        _append_pattern_ccx(
            circuit,
            [work[8 + state_value], done],
            [1, 0],
            row_active,
        )
        pair = _q_pair(q_values, state_value)
        _append_compare_three_bit_values(
            circuit, pair[:3], pair[3:], greater, equal, compare_scratch
        )

        if epsilon == 0.5:
            circuit.ccx(row_active, explore_coin, random_row)
            circuit.ccx(random_row, choice_coin, action)
            circuit.ccx(row_active, explore_coin, exploit_row)
            circuit.cx(row_active, exploit_row)
        else:
            circuit.cx(row_active, exploit_row)

        circuit.ccx(exploit_row, greater, action)
        circuit.ccx(exploit_row, equal, tie_row)
        circuit.ccx(tie_row, choice_coin, action)

        circuit.ccx(exploit_row, equal, tie_row)
        if epsilon == 0.5:
            circuit.cx(row_active, exploit_row)
            circuit.ccx(row_active, explore_coin, exploit_row)
            circuit.ccx(row_active, explore_coin, random_row)
        else:
            circuit.cx(row_active, exploit_row)

        _append_compare_three_bit_values(
            circuit, pair[:3], pair[3:], greater, equal, compare_scratch
        )
        _append_pattern_ccx(
            circuit,
            [work[8 + state_value], done],
            [1, 0],
            row_active,
        )

    _clear_state_flags(circuit, state_bits, work)
    _reset_workspace(circuit, workspace)


def append_update(
    circuit: QuantumCircuit,
    q_values: Sequence[Qubit],
    state_bits: Sequence[Qubit],
    done: Qubit,
    action: Qubit,
    next_state_bits: Sequence[Qubit],
    next_done: Qubit,
    reward: Qubit,
    workspace: CartPoleLearnerWorkspace,
    *,
    learning_enabled: bool = True,
) -> None:
    """Append one masked, saturating three-bit Q-learning update.

    On an active transition, this replaces only ``Q(state, action)``. The
    target is ``reward`` if ``next_done`` is one. Otherwise it is
    ``min(7, reward + max_a Q(next_state, a))``. This uses alpha=gamma=1 and
    unsigned integer rewards. If ``done`` is one, the Q table is unchanged.

    The update first decodes the next state, compares its two actions for each
    possible row, and copies the selected maximum into scratch. It then builds
    the reward-adjusted target in separate scratch bits. This extra copy keeps
    saturation reversible until the old target is discarded by workspace
    reset. Finally, one state/action cell is swapped with the target. State,
    terminal, action, reward, and all unselected Q qubits are preserved.

    Args:
        circuit: Circuit to extend.
        q_values: The 96 Q-table qubits in state/action/bit order.
        state_bits: Four current coordinate-sign qubits, least-significant
            state-index bit first.
        done: One-qubit old terminal mask; a terminal row does not update.
        action: One-qubit action selected for the current transition.
        next_state_bits: Four next coordinate-sign qubits, in the same order.
        next_done: One-qubit terminal mask after the transition.
        reward: One-qubit unsigned reward (zero or one).
        workspace: Forty scratch qubits shared with other circuit components.
        learning_enabled: Keep the table fixed when false.

    Raises:
        ValueError: If register sizes or aliases are invalid.
    """
    _validate_q_values(q_values)
    _validate_state_bits(state_bits)
    _validate_state_bits(next_state_bits, name="next_state_bits")
    live = [
        *q_values,
        *state_bits,
        done,
        action,
        *next_state_bits,
        next_done,
        reward,
    ]
    _validate_workspace(workspace, live)
    if len(set(live)) != len(live):
        raise ValueError("Q values, update inputs, and reward must be distinct")

    _reset_workspace(circuit, workspace)
    if not learning_enabled:
        return

    work = workspace.qubits
    target = work[35:38]
    row_active = work[24]
    max_zero = work[25]
    greater = work[26]
    equal = work[27]
    compare_scratch = work[28:35]
    max_one = work[38]

    # Store max_a Q(next_state, a) in target, gated by the one-hot address.
    _compute_state_flags(circuit, next_state_bits, work)
    for state_value in range(STATE_COUNT):
        _append_pattern_ccx(
            circuit,
            [work[8 + state_value], next_done],
            [1, 0],
            row_active,
        )
        pair = _q_pair(q_values, state_value)
        _append_compare_three_bit_values(
            circuit, pair[:3], pair[3:], greater, equal, compare_scratch
        )
        _append_pattern_ccx(circuit, [row_active, greater], [1, 0], max_zero)
        circuit.ccx(row_active, greater, max_one)
        for bit_index in range(VALUE_BITS):
            circuit.ccx(max_zero, pair[bit_index], target[bit_index])
            circuit.ccx(max_one, pair[bit_index + VALUE_BITS], target[bit_index])
        circuit.ccx(row_active, greater, max_one)
        _append_pattern_ccx(circuit, [row_active, greater], [1, 0], max_zero)
        _append_compare_three_bit_values(
            circuit, pair[:3], pair[3:], greater, equal, compare_scratch
        )
        _append_pattern_ccx(
            circuit,
            [work[8 + state_value], next_done],
            [1, 0],
            row_active,
        )
    _clear_state_flags(circuit, next_state_bits, work)

    # Build target + reward modulo eight, with carry-out setting 111 instead
    # of wrapping to 000. The old target remains unchanged during this sum.
    new_target = work[0:3]
    carry_one, carry_two, carry_three = work[3:6]
    for bit_index in range(VALUE_BITS):
        circuit.cx(target[bit_index], new_target[bit_index])
    circuit.cx(reward, new_target[0])
    circuit.ccx(target[0], reward, carry_one)
    circuit.cx(carry_one, new_target[1])
    circuit.ccx(target[1], carry_one, carry_two)
    circuit.cx(carry_two, new_target[2])
    circuit.ccx(target[2], carry_two, carry_three)
    for bit in new_target:
        circuit.cx(carry_three, bit)
    circuit.ccx(target[2], carry_two, carry_three)
    circuit.ccx(target[1], carry_one, carry_two)
    circuit.ccx(target[0], reward, carry_one)
    for bit_index in range(VALUE_BITS):
        circuit.swap(target[bit_index], new_target[bit_index])
    for qubit in new_target:
        circuit.reset(qubit)

    # Select and overwrite exactly one cell. A two-CCX flag keeps the
    # state/action/done predicate out of a high-control MCX gate.
    selected_state = work[24]
    selected_cell = work[39]
    _compute_state_flags(circuit, state_bits, work)
    for state_value in range(STATE_COUNT):
        entry = 2 * state_value
        for action_value in range(ACTION_COUNT):
            _append_pattern_ccx(
                circuit,
                [work[8 + state_value], action],
                [1, action_value],
                selected_state,
            )
            _append_pattern_ccx(circuit, [selected_state, done], [1, 0], selected_cell)
            bit_start = VALUE_BITS * (entry + action_value)
            for bit_index in range(VALUE_BITS):
                circuit.cswap(
                    selected_cell, q_values[bit_start + bit_index], target[bit_index]
                )
            _append_pattern_ccx(circuit, [selected_state, done], [1, 0], selected_cell)
            _append_pattern_ccx(
                circuit,
                [work[8 + state_value], action],
                [1, action_value],
                selected_state,
            )
    _clear_state_flags(circuit, state_bits, work)
    _reset_workspace(circuit, workspace)


def _validate_q_values(q_values: Sequence[Qubit]) -> None:
    if len(q_values) != QUBIT_COUNT:
        raise ValueError(f"q_values must contain exactly {QUBIT_COUNT} qubits")
    if len(set(q_values)) != QUBIT_COUNT:
        raise ValueError("q_values qubits must be distinct")


def _validate_state_bits(
    state_bits: Sequence[Qubit], *, name: str = "state_bits"
) -> None:
    if len(state_bits) != STATE_BITS:
        raise ValueError(f"{name} must contain exactly {STATE_BITS} qubits")
    if len(set(state_bits)) != STATE_BITS:
        raise ValueError(f"{name} qubits must be distinct")


def _validate_workspace(
    workspace: CartPoleLearnerWorkspace, live_qubits: Sequence[Qubit]
) -> None:
    if len(set(workspace.qubits)) != WORKSPACE_QUBITS:
        raise ValueError("workspace qubits must be distinct")
    if set(workspace.qubits).intersection(live_qubits):
        raise ValueError("workspace qubits must not alias live inputs")


def _reset_workspace(
    circuit: QuantumCircuit, workspace: CartPoleLearnerWorkspace
) -> None:
    for qubit in workspace.qubits:
        circuit.reset(qubit)


def _q_pair(q_values: Sequence[Qubit], state_value: int) -> list[Qubit]:
    start = VALUE_BITS * ACTION_COUNT * state_value
    return [*q_values[start : start + VALUE_BITS * ACTION_COUNT]]


def _append_pattern_ccx(
    circuit: QuantumCircuit,
    controls: Sequence[Qubit],
    pattern: Sequence[int],
    target: Qubit,
) -> None:
    """Toggle target for one two-control computational-basis pattern."""
    if len(controls) != 2 or len(pattern) != 2:
        raise ValueError("pattern CCX requires exactly two controls")
    zero_controls = [
        qubit for qubit, bit in zip(controls, pattern, strict=True) if bit == 0
    ]
    for qubit in zero_controls:
        circuit.x(qubit)
    circuit.ccx(controls[0], controls[1], target)
    for qubit in reversed(zero_controls):
        circuit.x(qubit)


def _compute_state_flags(
    circuit: QuantumCircuit, state_bits: Sequence[Qubit], work: Sequence[Qubit]
) -> None:
    """Compute 16 address flags from two pairs, without a large MCX gate."""
    for pair_index, pair_start in enumerate((0, 2)):
        pair_flags = work[4 * pair_index : 4 * pair_index + 4]
        for pair_value, flag in enumerate(pair_flags):
            _append_pattern_ccx(
                circuit,
                state_bits[pair_start : pair_start + 2],
                [pair_value & 1, (pair_value >> 1) & 1],
                flag,
            )
    for state_value in range(STATE_COUNT):
        circuit.ccx(
            work[state_value & 3],
            work[4 + (state_value >> 2)],
            work[8 + state_value],
        )
    for pair_index, pair_start in reversed(tuple(enumerate((0, 2)))):
        pair_flags = work[4 * pair_index : 4 * pair_index + 4]
        for pair_value, flag in enumerate(pair_flags):
            _append_pattern_ccx(
                circuit,
                state_bits[pair_start : pair_start + 2],
                [pair_value & 1, (pair_value >> 1) & 1],
                flag,
            )


def _clear_state_flags(
    circuit: QuantumCircuit, state_bits: Sequence[Qubit], work: Sequence[Qubit]
) -> None:
    """Clear a previously computed one-hot address and its pair scratch."""
    for pair_index, pair_start in enumerate((0, 2)):
        pair_flags = work[4 * pair_index : 4 * pair_index + 4]
        for pair_value, flag in enumerate(pair_flags):
            _append_pattern_ccx(
                circuit,
                state_bits[pair_start : pair_start + 2],
                [pair_value & 1, (pair_value >> 1) & 1],
                flag,
            )
    for state_value in range(STATE_COUNT):
        circuit.ccx(
            work[state_value & 3],
            work[4 + (state_value >> 2)],
            work[8 + state_value],
        )
    for pair_index, pair_start in reversed(tuple(enumerate((0, 2)))):
        pair_flags = work[4 * pair_index : 4 * pair_index + 4]
        for pair_value, flag in enumerate(pair_flags):
            _append_pattern_ccx(
                circuit,
                state_bits[pair_start : pair_start + 2],
                [pair_value & 1, (pair_value >> 1) & 1],
                flag,
            )


def _append_compare_three_bit_values(
    circuit: QuantumCircuit,
    left: Sequence[Qubit],
    right: Sequence[Qubit],
    greater: Qubit,
    equal: Qubit,
    scratch: Sequence[Qubit],
) -> None:
    """Toggle ``greater`` and ``equal`` for two three-bit values.

    ``left`` and ``right`` are least-significant-bit first. Seven scratch bits
    hold per-bit equality and short prefix conjunctions. All seven are clear
    when this helper returns.
    """
    if len(left) != VALUE_BITS or len(right) != VALUE_BITS:
        raise ValueError("comparison values must contain three bits each")
    if len(scratch) != 7:
        raise ValueError("three-bit comparison requires exactly seven scratch bits")
    eq0, eq1, eq2, prefix, term, eq_prefix, eq_term = scratch
    for bit, flag in zip(range(VALUE_BITS), (eq0, eq1, eq2), strict=True):
        circuit.x(flag)
        circuit.cx(left[bit], flag)
        circuit.cx(right[bit], flag)

    # Most significant differing bit: right > left.
    _append_pattern_ccx(circuit, [right[2], left[2]], [1, 0], greater)

    # Equal high bit, then right's middle bit is one and left's is zero.
    circuit.ccx(eq2, right[1], prefix)
    _append_pattern_ccx(circuit, [prefix, left[1]], [1, 0], greater)
    circuit.ccx(eq2, right[1], prefix)

    # Equal high and middle bits, then right's low bit is one and left's is zero.
    circuit.ccx(eq2, eq1, prefix)
    circuit.ccx(prefix, right[0], term)
    _append_pattern_ccx(circuit, [term, left[0]], [1, 0], greater)
    circuit.ccx(prefix, right[0], term)
    circuit.ccx(eq2, eq1, prefix)

    # Equality is the conjunction of all three per-bit equality flags.
    circuit.ccx(eq2, eq1, eq_prefix)
    circuit.ccx(eq_prefix, eq0, eq_term)
    circuit.cx(eq_term, equal)
    circuit.ccx(eq_prefix, eq0, eq_term)
    circuit.ccx(eq2, eq1, eq_prefix)

    equality_bits = tuple(zip(range(VALUE_BITS), (eq0, eq1, eq2), strict=True))
    for bit, flag in reversed(equality_bits):
        circuit.cx(right[bit], flag)
        circuit.cx(left[bit], flag)
        circuit.x(flag)
