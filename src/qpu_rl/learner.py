"""Gate-based policy selection and tabular Q updates for the frozen task."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import Qubit


@dataclass(frozen=True)
class LearnerWorkspace:
    """Four scratch qubits reused by policy selection and Q updates.

    Create a four-qubit ``QuantumRegister`` and pass its qubits to this class,
    preferably with :meth:`from_register`. Policy uses two coins and two
    comparison bits. Updates use two target bits and two comparison bits. The
    functions reset all workspace qubits at entry and exit. They do not reset
    Q-table or live input qubits.
    """

    qubits: tuple[Qubit, Qubit, Qubit, Qubit]

    def __post_init__(self) -> None:
        if len(self.qubits) != 4:
            raise ValueError("LearnerWorkspace requires exactly four qubits")
        if len(set(self.qubits)) != 4:
            raise ValueError("LearnerWorkspace qubits must be distinct")

    @classmethod
    def from_register(cls, register: Sequence[Qubit]) -> LearnerWorkspace:
        """Build a workspace from a four-qubit quantum register."""
        qubits = tuple(register)
        if len(qubits) != 4:
            raise ValueError("workspace register must contain exactly four qubits")
        return cls((qubits[0], qubits[1], qubits[2], qubits[3]))


def append_policy(
    circuit: QuantumCircuit,
    q_values: Sequence[Qubit],
    state: Qubit,
    done: Qubit,
    action: Qubit,
    workspace: LearnerWorkspace,
    epsilon: float = 0.5,
) -> None:
    """Append epsilon-greedy action selection with uniform tie breaking.

    The four Q values are unsigned two-bit values. ``q_values`` has eight
    qubits in entry-major order; each entry is least-significant bit first and
    entry ``2 * state + action`` occupies indices ``2 * entry:2 * entry + 2``.
    ``state`` and ``done`` are single qubits. ``action`` is a single output
    qubit that must be in ``|0>`` when this function is called.

    The supported settings are epsilon 1/2 (training) and zero (evaluation).
    A Hadamard coin selects exploration during training. A second Hadamard
    coin supplies both the random action and uniform tie breaking. Resets at
    the end discard the coins and leave the output as a classical mixture.
    When ``done`` is one, no gate changes ``action``.

    Args:
        circuit: Circuit to extend.
        q_values: The eight Q-table qubits in the layout described above.
        state: One-qubit state input.
        done: One-qubit terminal mask.
        action: Zero-initialized one-qubit action output.
        workspace: Four scratch qubits.
        epsilon: Exploration probability; must be 0 or 0.5.

    Raises:
        ValueError: If register sizes, qubit aliases, or epsilon are invalid.
    """
    _validate_q_values(q_values)
    _validate_workspace_inputs(workspace, [*q_values, state, done, action])
    live_qubits = [*q_values, state, done, action]
    if len(set(live_qubits)) != len(live_qubits):
        raise ValueError("Q values and policy qubits must be distinct")
    if epsilon not in (0.0, 0.5):
        raise ValueError("epsilon must be 0.0 (evaluation) or 0.5 (training)")

    coin_explore, coin_choice, greater, comparison_scratch = workspace.qubits
    _reset_workspace(circuit, workspace)
    if epsilon == 0.5:
        circuit.h(coin_explore)
    circuit.h(coin_choice)

    # Exploration is a uniform random action, gated by the exploration coin.
    if epsilon == 0.5:
        _append_pattern_xor(
            circuit,
            [coin_explore, coin_choice, done],
            [1, 1, 0],
            action,
        )

    # Compute a reversible comparison for each state. Exact patterns are used
    # only for the four tie cases; the greater-than flag handles the other
    # values with a small comparator.
    for state_value in range(2):
        pair = _q_pair(q_values, state_value)
        _append_greater_flag(
            circuit,
            pair,
            state,
            state_value,
            greater,
            comparison_scratch,
        )
        greater_controls = [state, greater, done]
        greater_pattern = [state_value, 1, 0]
        if epsilon == 0.5:
            greater_controls.append(coin_explore)
            greater_pattern.append(0)
        _append_pattern_xor(circuit, greater_controls, greater_pattern, action)

        for value in range(4):
            controls = [state, *pair, done]
            pattern = [
                state_value,
                *_two_bit_pattern(value),
                *_two_bit_pattern(value),
                0,
            ]
            if epsilon == 0.5:
                controls.append(coin_explore)
                pattern.append(0)
            _append_pattern_xor(
                circuit,
                [*controls, coin_choice],
                [*pattern, 1],
                action,
            )

        _append_greater_flag(
            circuit,
            pair,
            state,
            state_value,
            greater,
            comparison_scratch,
        )

    _reset_workspace(circuit, workspace)


def append_update(
    circuit: QuantumCircuit,
    q_values: Sequence[Qubit],
    state: Qubit,
    done: Qubit,
    action: Qubit,
    next_state: Qubit,
    next_done: Qubit,
    reward: Sequence[Qubit],
    workspace: LearnerWorkspace,
    *,
    learning_enabled: bool = True,
    bootstrap_enabled: bool = True,
) -> None:
    """Append a masked, two-bit Q-learning update.

    On an active transition, this replaces only ``Q(2 * state + action)``.
    The target is the two-bit reward when ``next_done`` is one. Otherwise it
    is the greater of the two Q values at ``next_state``. Learning uses
    alpha=gamma=1, so the target overwrites the selected entry. If
    ``bootstrap_enabled`` is false, the nonterminal target is zero. If
    ``learning_enabled`` is false, the table stays fixed and workspace is
    reset.

    Q values, scalar registers, and the reward pair are computational-basis
    data. Workspace qubits zero and one hold the target, then the old selected
    Q value. The other two qubits hold reversible comparison scratch. Reset
    discards the old value after overwrite.
    The routine does not reset a Q qubit or an input qubit. All lookups and
    selection logic are ordinary controlled gates; Python only constructs a
    fixed gate sequence.

    Args:
        circuit: Circuit to extend.
        q_values: Eight Q-table qubits, entry-major and LSB-first.
        state: One-qubit state before this transition.
        done: One-qubit old terminal mask; updates are skipped when it is one.
        action: One-qubit action for this transition.
        next_state: One-qubit successor state.
        next_done: One-qubit successor terminal mask.
        reward: Two reward qubits in least-significant-bit-first order.
        workspace: Four scratch qubits.
        learning_enabled: Keep the table fixed when false.
        bootstrap_enabled: Use the nonterminal Q maximum when true.

    Raises:
        ValueError: If register sizes or qubit aliases are invalid.
    """
    _validate_q_values(q_values)
    if len(reward) != 2:
        raise ValueError("reward must contain exactly two qubits (LSB first)")
    all_live = [
        *q_values,
        state,
        done,
        action,
        next_state,
        next_done,
        *reward,
    ]
    _validate_workspace_inputs(workspace, all_live)
    if len(set(all_live)) != len(all_live):
        raise ValueError("Q values, inputs, and reward qubits must be distinct")
    if not learning_enabled:
        _reset_workspace(circuit, workspace)
        return

    target_low, target_high, greater, comparison_scratch = workspace.qubits
    _reset_workspace(circuit, workspace)

    # Terminal targets copy the reward into the clean target register.
    circuit.ccx(next_done, reward[0], target_low)
    circuit.ccx(next_done, reward[1], target_high)

    if bootstrap_enabled:
        # Compare the two next-state values once, then select the larger pair.
        for state_value in range(2):
            pair = _q_pair(q_values, state_value)
            _append_greater_flag(
                circuit,
                pair,
                next_state,
                state_value,
                greater,
                comparison_scratch,
            )
            for bit_index, target in enumerate((target_low, target_high)):
                left_value = pair[bit_index]
                right_value = pair[bit_index + 2]
                _append_pattern_xor(
                    circuit,
                    [next_state, next_done, left_value],
                    [state_value, 0, 1],
                    target,
                )
                _append_pattern_xor(
                    circuit,
                    [next_state, next_done, greater, left_value],
                    [state_value, 0, 1, 1],
                    target,
                )
                _append_pattern_xor(
                    circuit,
                    [next_state, next_done, greater, right_value],
                    [state_value, 0, 1, 1],
                    target,
                )
            _append_greater_flag(
                circuit,
                pair,
                next_state,
                state_value,
                greater,
                comparison_scratch,
            )

    # A controlled swap implements overwrite. The first CNOT changes the
    # right bit into the XOR needed for the Fredkin identity; the multi-
    # controlled X and final CNOT complete the swap.
    for state_value in range(2):
        for action_value in range(2):
            entry = 2 * (2 * state_value + action_value)
            _append_controlled_swap(
                circuit,
                [state, action, done],
                [state_value, action_value, 0],
                q_values[entry],
                target_low,
            )
            _append_controlled_swap(
                circuit,
                [state, action, done],
                [state_value, action_value, 0],
                q_values[entry + 1],
                target_high,
            )

    _reset_workspace(circuit, workspace)


def _validate_q_values(q_values: Sequence[Qubit]) -> None:
    if len(q_values) != 8:
        raise ValueError("q_values must contain exactly eight qubits")
    if len(set(q_values)) != 8:
        raise ValueError("q_values qubits must be distinct")


def _validate_workspace_inputs(
    workspace: LearnerWorkspace, live_qubits: Sequence[Qubit]
) -> None:
    if len(set(workspace.qubits)) != 4:
        raise ValueError("workspace qubits must be distinct")
    if set(workspace.qubits).intersection(live_qubits):
        raise ValueError("workspace qubits must not alias live inputs")


def _reset_workspace(circuit: QuantumCircuit, workspace: LearnerWorkspace) -> None:
    for qubit in workspace.qubits:
        circuit.reset(qubit)


def _q_pair(q_values: Sequence[Qubit], state_value: int) -> list[Qubit]:
    start = 4 * state_value
    return [*q_values[start : start + 4]]


def _two_bit_pattern(value: int) -> tuple[int, int]:
    return (value & 1, (value >> 1) & 1)


def _append_pattern_xor(
    circuit: QuantumCircuit,
    controls: Sequence[Qubit],
    pattern: Sequence[int],
    target: Qubit,
) -> None:
    """Toggle target for one exact computational-basis control pattern."""
    zero_controls = [
        qubit for qubit, bit in zip(controls, pattern, strict=True) if bit == 0
    ]
    for qubit in zero_controls:
        circuit.x(qubit)
    circuit.mcx(list(controls), target)
    for qubit in reversed(zero_controls):
        circuit.x(qubit)


def _append_greater_flag(
    circuit: QuantumCircuit,
    pair: Sequence[Qubit],
    selector: Qubit,
    selector_value: int,
    greater: Qubit,
    scratch: Qubit,
) -> None:
    """Toggle ``greater`` when action-one's two-bit value exceeds action-zero.

    ``pair`` is ``[left_lsb, left_msb, right_lsb, right_msb]``. The scratch
    bit temporarily stores equality of the high bits. It is uncomputed before
    return, so callers can also uncompute ``greater`` by calling this helper
    a second time.
    """
    left_low, left_high, right_low, right_high = pair
    # 1 XOR both bits is one exactly when the high bits are equal.
    circuit.x(scratch)
    circuit.cx(left_high, scratch)
    circuit.cx(right_high, scratch)

    # The high-bit and low-bit greater-than cases are mutually exclusive.
    _append_pattern_xor(
        circuit,
        [selector, right_high, left_high],
        [selector_value, 1, 0],
        greater,
    )
    _append_pattern_xor(
        circuit,
        [selector, scratch, right_low, left_low],
        [selector_value, 1, 1, 0],
        greater,
    )

    circuit.cx(right_high, scratch)
    circuit.cx(left_high, scratch)
    circuit.x(scratch)


def _append_controlled_swap(
    circuit: QuantumCircuit,
    controls: Sequence[Qubit],
    pattern: Sequence[int],
    left: Qubit,
    right: Qubit,
) -> None:
    """Swap two bits when all controls match, without another scratch bit."""
    circuit.cx(left, right)
    _append_pattern_xor(circuit, [*controls, right], [*pattern, 1], left)
    circuit.cx(left, right)
