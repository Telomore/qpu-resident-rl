"""Classical specification and Qiskit gates for the synthetic task."""

from collections.abc import Sequence
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import Qubit

_Bit = Qubit | int


def _validate_binary(name: str, value: int) -> None:
    """Raise ``ValueError`` when ``value`` is not an integer bit."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1; received {value!r}")


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """Action labels that define the two rewarding transitions.

    Attributes:
        quit_action: Action that ends the episode at state zero for reward one.
        good_action: Action that earns reward three at state one.
    """

    quit_action: int = 0
    good_action: int = 1

    def __post_init__(self) -> None:
        """Validate the binary action labels."""
        _validate_binary("quit_action", self.quit_action)
        _validate_binary("good_action", self.good_action)


def transition(
    state: int, done: int, action: int, task: TaskSpec
) -> tuple[int, int, int]:
    """Return the task result for one state, done flag, and action.

    Args:
        state: Current state bit. State zero is the start state.
        done: Current terminal flag.
        action: Selected action bit.
        task: Binary action labels for this task instance.

    Returns:
        A tuple of ``(next_state, next_done, reward)``. Reward is in task
        points and has the range 0 through 3.

    Raises:
        TypeError: If ``task`` is not a ``TaskSpec``.
        ValueError: If a bit argument is not zero or one.
    """
    if not isinstance(task, TaskSpec):
        raise TypeError("task must be a TaskSpec")
    _validate_binary("state", state)
    _validate_binary("done", done)
    _validate_binary("action", action)

    if done:
        return state, 1, 0
    if state == 0:
        if action == task.quit_action:
            return 0, 1, 1
        return 1, 0, 0
    if action == task.good_action:
        return 1, 1, 3
    return 1, 1, 0


def _pattern_value(pattern: Sequence[int]) -> int:
    """Encode control values using Qiskit's little-endian control ordering."""
    return sum(bit << index for index, bit in enumerate(pattern))


def _append_pattern_toggle(
    circuit: QuantumCircuit,
    controls: Sequence[_Bit],
    pattern: Sequence[int],
    target: _Bit,
) -> None:
    """Toggle ``target`` when all controls match ``pattern``."""
    circuit.mcx(list(controls), target, ctrl_state=_pattern_value(pattern))


def append_transition(
    circuit: QuantumCircuit,
    state: _Bit,
    done: _Bit,
    action: _Bit,
    next_state: _Bit,
    next_done: _Bit,
    reward: Sequence[_Bit],
    task: TaskSpec,
) -> None:
    """Append an input-preserving task transition to ``circuit``.

    The five scalar arguments are individual qubit references or qubit indices.
    ``reward`` contains two output qubits in least-significant-bit-first order.
    All output qubits must start in zero. The circuit toggles output bits and
    preserves the state, done, and action inputs.

    The gates implement the Boolean transition directly. Open-control MCX gates
    represent zero-valued controls without workspace qubits or classical tests.

    Args:
        circuit: Circuit to extend.
        state: Input state qubit or index.
        done: Input terminal-flag qubit or index.
        action: Input action qubit or index.
        next_state: Zero-initialized next-state output qubit or index.
        next_done: Zero-initialized next-terminal-flag output qubit or index.
        reward: Two zero-initialized qubits, ordered ``[reward_bit_0, bit_1]``.
        task: Binary action labels for this task instance.

    Raises:
        TypeError: If ``task`` is not a ``TaskSpec``.
        ValueError: If ``reward`` does not contain exactly two qubit references.
    """
    if not isinstance(task, TaskSpec):
        raise TypeError("task must be a TaskSpec")
    if len(reward) != 2:
        raise ValueError("reward must contain two qubit references (LSB first)")

    # The next state is one for state one, or for an active state-zero
    # transition that does not take the quit action.
    circuit.cx(state, next_state)
    _append_pattern_toggle(
        circuit,
        (done, state, action),
        (0, 0, 1 - task.quit_action),
        next_state,
    )

    # The next episode is terminal if it was already terminal, if state one is
    # active, or if the active state-zero action is quit_action. The three
    # terms below are disjoint, so each can toggle the zero output once.
    circuit.cx(done, next_done)
    _append_pattern_toggle(circuit, (done, state), (0, 1), next_done)
    _append_pattern_toggle(
        circuit,
        (done, state, action),
        (0, 0, task.quit_action),
        next_done,
    )

    # reward=3 at state one on good_action. Copy that low reward bit from the
    # high bit, then add the state-zero quit reward to bit zero.
    _append_pattern_toggle(
        circuit,
        (done, state, action),
        (0, 1, task.good_action),
        reward[1],
    )
    circuit.cx(reward[1], reward[0])
    _append_pattern_toggle(
        circuit,
        (done, state, action),
        (0, 0, task.quit_action),
        reward[0],
    )
