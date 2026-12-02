"""Quantum entangler probes and GHZ preparation circuits.

The policy bit remains part of the quantum state throughout each operation.
It controls a CX when its value matches ``good_action`` and a CZ otherwise.
"""

from collections.abc import Sequence
from math import pi

from qiskit import QuantumCircuit
from qiskit.circuit import Qubit

_Bit = Qubit | int


def _validate_binary(name: str, value: int) -> None:
    """Raise ``ValueError`` when ``value`` is not an integer bit."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1; received {value!r}")


def _validate_system(system: Sequence[_Bit]) -> None:
    """Validate that a GHZ circuit has at least one system qubit."""
    if len(system) < 1:
        raise ValueError("system must contain at least one qubit")


def append_selected_entangler(
    circuit: QuantumCircuit,
    left: _Bit,
    right: _Bit,
    policy_high: _Bit,
    good_action: int,
) -> None:
    """Apply the policy-selected CX or CZ while preserving the policy bit.

    The action is the computational-basis value of ``policy_high``. The circuit
    applies CX when that value equals ``good_action`` and CZ otherwise. The
    operation is coherent when the policy qubit is in superposition.

    Args:
        circuit: Circuit to extend.
        left: Control-side system qubit for the CX action.
        right: Target-side system qubit for the CX action.
        policy_high: Policy action qubit. It is preserved by this operation.
        good_action: Action label that selects CX; the other label selects CZ.

    Raises:
        ValueError: If ``good_action`` is not an integer bit.
    """
    _validate_binary("good_action", good_action)

    # A two-control X implements the selected CX. X gates around the policy
    # control implement an open control when action zero is the selected value.
    if good_action == 0:
        circuit.x(policy_high)
        circuit.ccx(policy_high, left, right)
        circuit.x(policy_high)
        circuit.mcp(pi, [policy_high, left], right)
    else:
        circuit.ccx(policy_high, left, right)
        circuit.x(policy_high)
        circuit.mcp(pi, [policy_high, left], right)
        circuit.x(policy_high)


def append_bell_probe(
    circuit: QuantumCircuit,
    left: _Bit,
    right: _Bit,
    policy_high: _Bit,
    reward: _Bit,
    good_action: int,
) -> None:
    """Append a Bell-state entangler probe and compute its zero-state reward.

    ``left``, ``right``, and ``reward`` must start in zero. The selected action
    prepares either the target Bell state (CX) or a non-target state (CZ). The
    Bell decoder leaves the decoded pair in the circuit. ``reward`` toggles iff
    both decoded bits are zero, so it is one with probability one for the good
    action and one quarter for the other action.

    Args:
        circuit: Circuit to extend.
        left: First probe qubit; also the CX control in the decoder.
        right: Second probe qubit; also the CX target in the decoder.
        policy_high: Policy action qubit, preserved by the probe.
        reward: Zero-initialized reward flag that is toggled on decoded ``00``.
        good_action: Action label that selects CX.

    Raises:
        ValueError: If ``good_action`` is not an integer bit.
    """
    _validate_binary("good_action", good_action)

    circuit.h(left)
    append_selected_entangler(circuit, left, right, policy_high, good_action)
    circuit.cx(left, right)
    circuit.h(left)
    circuit.mcx([left, right], reward, ctrl_state=0)


def append_ghz_candidate(
    circuit: QuantumCircuit,
    system: Sequence[_Bit],
    policy_highs: Sequence[_Bit],
    good_actions: Sequence[int],
) -> None:
    """Prepare a chain GHZ candidate using one selected entangler per edge.

    The first system qubit receives a Hadamard. Each edge then applies the
    entangler selected by its policy bit. All system qubits must start in zero.
    For a chain with ``N`` system qubits, both edge sequences must have length
    ``N - 1``. Policy qubits are preserved.

    Args:
        circuit: Circuit to extend.
        system: Ordered chain of system qubits.
        policy_highs: Action qubits for edges ``(i, i + 1)``.
        good_actions: Good-action label for each corresponding edge.

    Raises:
        ValueError: If the system is empty, edge sequence lengths do not match,
            or a good-action label is not an integer bit.
    """
    _validate_system(system)
    edge_count = len(system) - 1
    if len(policy_highs) != edge_count or len(good_actions) != edge_count:
        raise ValueError("policy_highs and good_actions must each have N - 1 items")
    for index, good_action in enumerate(good_actions):
        _validate_binary(f"good_actions[{index}]", good_action)

    circuit.h(system[0])
    for index, (policy_high, good_action) in enumerate(
        zip(policy_highs, good_actions, strict=True)
    ):
        append_selected_entangler(
            circuit,
            system[index],
            system[index + 1],
            policy_high,
            good_action,
        )


def append_ghz_verifier(circuit: QuantumCircuit, system: Sequence[_Bit]) -> None:
    """Append inverse GHZ preparation for exact all-zero fidelity sampling.

    After candidate preparation, this operation applies CX gates along the
    chain in reverse order, then applies H to ``system[0]``. Measuring all
    system qubits gives an all-zero probability equal to candidate fidelity with
    the GHZ target.

    Args:
        circuit: Circuit to extend.
        system: Ordered chain of system qubits used during candidate preparation.

    Raises:
        ValueError: If ``system`` is empty.
    """
    _validate_system(system)
    for index in range(len(system) - 2, -1, -1):
        circuit.cx(system[index], system[index + 1])
    circuit.h(system[0])
