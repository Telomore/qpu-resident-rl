"""Gate-based two-bit confidence policy updates."""

from __future__ import annotations

from collections.abc import Sequence

from qiskit import QuantumCircuit
from qiskit.circuit import Qubit


def append_switch_update(
    circuit: QuantumCircuit,
    policy: Qubit,
    reward: Qubit,
    *,
    learning_enabled: bool = True,
    invert_reward: bool = False,
) -> None:
    """Append a one-bit reward-driven policy update.

    The policy bit is one when action one is selected. A zero reward toggles
    that preference. A one reward keeps the current preference. The update
    uses the gates ``X(reward), CX(reward, policy), X(reward)`` so it preserves
    the reward. When ``invert_reward`` is true, the policy toggles on physical
    reward one instead.

    Args:
        circuit: Circuit to extend.
        policy: One-qubit action preference to update.
        reward: One-qubit success flag, which remains unchanged.
        learning_enabled: Keep the policy unchanged when false.
        invert_reward: Toggle on the opposite reward value.

    Raises:
        TypeError: If a learning or inversion flag is not a bool.
        ValueError: If policy and reward are the same qubit.
    """
    if not isinstance(learning_enabled, bool):
        raise TypeError("learning_enabled must be a bool")
    if not isinstance(invert_reward, bool):
        raise TypeError("invert_reward must be a bool")
    if policy == reward:
        raise ValueError("policy and reward qubits must be distinct")
    if not learning_enabled:
        return

    if invert_reward:
        circuit.cx(reward, policy)
    else:
        # A zero-control CX is the NOT of reward, controlled on policy.
        circuit.x(reward)
        circuit.cx(reward, policy)
        circuit.x(reward)


def append_confidence_update(
    circuit: QuantumCircuit,
    confidence: Sequence[Qubit],
    reward: Qubit,
    workspace: Sequence[Qubit],
    learning_enabled: bool = True,
    invert_reward: bool = False,
) -> None:
    """Append one saturating confidence update to ``circuit``.

    ``confidence`` contains two qubits in least-significant-bit-first order.
    Their computational-basis value ``c`` is in ``{0, 1, 2, 3}``. Values zero
    and one select action zero; values two and three select action one. The
    reward is one for a successful probe. On success, the policy strengthens
    its current preference. On failure, it moves toward the other action.

    The update table is ``(c, r) -> c'``:

    .. code-block:: text

       c   r=0  r=1
       0     1    0
       1     2    0
       2     1    3
       3     2    3

    The two clean workspace qubits hold the replacement value. The old value
    moves into workspace during the swap and is discarded by reset. The
    reward is preserved. ``invert_reward`` applies an X before the lookup and
    restores the original reward with a second X after the lookup.

    Args:
        circuit: Circuit to extend.
        confidence: Two policy-memory qubits, least-significant bit first.
        reward: One success flag qubit.
        workspace: Two scratch qubits. They are reset at entry and exit.
        learning_enabled: Leave confidence unchanged when false.
        invert_reward: Use the opposite reward as the update signal.

    Raises:
        ValueError: If register lengths are invalid or qubits alias.
    """
    _validate_inputs(confidence, reward, workspace)

    _reset_workspace(circuit, workspace)
    if not learning_enabled:
        return

    confidence_low, confidence_high = confidence
    new_low, new_high = workspace

    if invert_reward:
        circuit.x(reward)

    # For the low output bit, these three control patterns are disjoint:
    # (~low & high), (~low & ~high & ~reward), and
    # (low & high & reward). Thus XOR accumulation writes the truth table.
    _append_pattern_xor(circuit, [confidence_low, confidence_high], [0, 1], new_low)
    _append_pattern_xor(
        circuit,
        [confidence_low, confidence_high, reward],
        [0, 0, 0],
        new_low,
    )
    _append_pattern_xor(
        circuit,
        [confidence_low, confidence_high, reward],
        [1, 1, 1],
        new_low,
    )

    # The high output is one exactly for (low & ~reward) or
    # (high & reward). These terms cannot overlap.
    _append_pattern_xor(circuit, [confidence_low, reward], [1, 0], new_high)
    _append_pattern_xor(circuit, [confidence_high, reward], [1, 1], new_high)

    circuit.swap(confidence_low, new_low)
    circuit.swap(confidence_high, new_high)
    _reset_workspace(circuit, workspace)

    if invert_reward:
        circuit.x(reward)


def _validate_inputs(
    confidence: Sequence[Qubit], reward: Qubit, workspace: Sequence[Qubit]
) -> None:
    if len(confidence) != 2:
        raise ValueError("confidence must contain exactly two qubits (LSB first)")
    if len(workspace) != 2:
        raise ValueError("workspace must contain exactly two qubits")
    if len(set(confidence)) != 2:
        raise ValueError("confidence qubits must be distinct")
    if len(set(workspace)) != 2:
        raise ValueError("workspace qubits must be distinct")

    live_qubits = [*confidence, reward]
    if len(set(live_qubits)) != 3:
        raise ValueError("confidence and reward qubits must be distinct")
    if set(workspace).intersection(live_qubits):
        raise ValueError("workspace qubits must not alias confidence or reward")


def _append_pattern_xor(
    circuit: QuantumCircuit,
    controls: Sequence[Qubit],
    pattern: Sequence[int],
    target: Qubit,
) -> None:
    """Toggle ``target`` when controls match one basis pattern."""
    zero_controls = [
        qubit for qubit, bit in zip(controls, pattern, strict=True) if bit == 0
    ]
    for qubit in zero_controls:
        circuit.x(qubit)
    circuit.mcx(list(controls), target)
    for qubit in reversed(zero_controls):
        circuit.x(qubit)


def _reset_workspace(circuit: QuantumCircuit, workspace: Sequence[Qubit]) -> None:
    """Discard scratch values and leave every workspace qubit in zero."""
    for qubit in workspace:
        circuit.reset(qubit)
