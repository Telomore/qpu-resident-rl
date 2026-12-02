"""Finite-state CartPole dynamics and an input-preserving Qiskit oracle.

The environment stores four quantized physical variables in eight bits. A
transition holds one binary force for five explicit Euler substeps. Circuit
construction compiles the deterministic transition table into a shared-prefix
algebraic-normal-form network. The circuit does not evaluate Python physics at
runtime.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Literal

from qiskit import QuantumCircuit
from qiskit.circuit import Qubit

_Bit = Qubit | int
_STATE_WIDTH = 8
_STATE_VARIABLES = 9  # Eight state bits and one action bit.
_OUTPUT_FUNCTIONS = 9  # Eight state deltas and the failure flag.
_ANF_SCRATCH = _STATE_VARIABLES

_STATE_CENTERS: tuple[tuple[float, float, float, float], ...] = (
    (-2.0, -0.05, 0.05, 2.0),
    (-1.4, -0.1, 0.1, 1.4),
    (-0.18, -0.005, 0.005, 0.18),
    (-1.0, -0.025, 0.025, 1.0),
)
_VARIABLE_NAMES = ("x", "x_dot", "theta", "theta_dot")
_VARIABLE_UNITS = ("m", "m/s", "rad", "rad/s")

_CART_MASS = 1.0
_POLE_MASS = 0.1
_POLE_HALF_LENGTH = 0.5
_GRAVITY = 9.8
_FORCE_MAGNITUDE = 10.0
_EULER_STEP_SECONDS = 0.02
_ACTION_HOLD_STEPS = 5
_POSITION_THRESHOLD = 2.4
_ANGLE_THRESHOLD_RADIANS = math.radians(12.0)
_TOTAL_MASS = _CART_MASS + _POLE_MASS
_POLE_MASS_LENGTH = _POLE_MASS * _POLE_HALF_LENGTH

_PHYSICS_SOURCE = (
    "https://github.com/Farama-Foundation/Gymnasium/blob/main/"
    "gymnasium/envs/classic_control/cartpole.py"
)


def _validate_bit(name: str, value: int) -> None:
    """Raise ``ValueError`` when ``value`` is not an integer bit."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError(f"{name} must be 0 or 1; received {value!r}")


def _validate_state(state: int) -> None:
    """Validate an eight-bit packed state."""
    if isinstance(state, bool) or not isinstance(state, int) or not 0 <= state < 256:
        raise ValueError(f"state must be an integer in 0..255; received {state!r}")


def _nearest_center(value: float, centers: Sequence[float]) -> int:
    """Return the nearest center index, with ties going to the lower index."""
    for upper_index in range(1, 4):
        boundary = (centers[upper_index - 1] + centers[upper_index]) / 2.0
        if value <= boundary:
            return upper_index - 1
    return 3


def _prefix_masks(mask: int) -> set[int]:
    """Return a trie node and its ancestors in increasing-variable order."""
    prefixes: set[int] = set()
    prefix = mask
    while prefix:
        prefixes.add(prefix)
        prefix ^= 1 << (prefix.bit_length() - 1)
    return prefixes


def decode_state(state: int) -> tuple[float, float, float, float]:
    """Decode an integer into ``(x, x_dot, theta, theta_dot)`` grid centers.

    Each physical variable occupies two bits. The x field is bits 0 through 1,
    followed by x velocity, pole angle, and pole angular velocity. Centers are
    ordered from negative to positive within each field.

    Args:
        state: Packed state in the inclusive range 0 through 255.

    Returns:
        Four physical values in metres, metres per second, radians, and radians
        per second.

    Raises:
        ValueError: If ``state`` is not an integer in the supported range.
    """
    _validate_state(state)
    return tuple(
        _STATE_CENTERS[variable][(state >> (2 * variable)) & 0b11]
        for variable in range(4)
    )  # type: ignore[return-value]


def encode_state(values: Sequence[float]) -> int:
    """Quantize four physical values into the packed eight-bit state.

    Values outside the center range saturate to the nearest outer center. A tie
    between centers goes to the lower index. Dynamics use this rule only after
    checking continuous failure thresholds.

    Args:
        values: The ordered values ``(x, x_dot, theta, theta_dot)``.

    Returns:
        The packed eight-bit state.

    Raises:
        ValueError: If there are not four finite real values.
    """
    if len(values) != 4:
        raise ValueError(
            "values must contain exactly four entries: x, x_dot, theta, and theta_dot"
        )
    encoded = 0
    for variable, raw_value in enumerate(values):
        if isinstance(raw_value, bool):
            raise ValueError(
                f"values[{variable}] must be finite; received {raw_value!r}"
            )
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"values[{variable}] must be a finite real number; "
                f"received {raw_value!r}"
            ) from error
        if not math.isfinite(value):
            raise ValueError(f"values[{variable}] must be finite; received {value!r}")
        encoded |= _nearest_center(value, _STATE_CENTERS[variable]) << (2 * variable)
    return encoded


def initial_state_codes(split: Literal["train", "eval"] = "train") -> tuple[int, ...]:
    """Return the balanced central-grid start states for one experiment split.

    The training support fixes cart position to code 1. The held-out evaluation
    support fixes it to code 2. The other three variables independently use
    codes 1 and 2 with equal probability. This is the finite-state abstraction
    of a small symmetric reset perturbation around zero.

    Args:
        split: ``"train"`` or ``"eval"``.

    Returns:
        Eight packed state codes, in ascending integer order. They represent
        equal probabilities in the corresponding start distribution.

    Raises:
        ValueError: If ``split`` is not ``"train"`` or ``"eval"``.
    """
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval'; received {split!r}")
    x_code = 1 if split == "train" else 2
    return tuple(
        sorted(
            x_code | (x_dot << 2) | (theta << 4) | (theta_dot << 6)
            for x_dot in (1, 2)
            for theta in (1, 2)
            for theta_dot in (1, 2)
        )
    )


def _euler_hold(state: int, action: int) -> tuple[int, bool]:
    """Integrate the standard CartPole equations for one held action."""
    x, x_dot, theta, theta_dot = decode_state(state)
    force = _FORCE_MAGNITUDE if action == 1 else -_FORCE_MAGNITUDE

    for _ in range(_ACTION_HOLD_STEPS):
        sine = math.sin(theta)
        cosine = math.cos(theta)
        temp = (force + _POLE_MASS_LENGTH * theta_dot**2 * sine) / _TOTAL_MASS
        theta_acceleration = (_GRAVITY * sine - cosine * temp) / (
            _POLE_HALF_LENGTH * (4.0 / 3.0 - _POLE_MASS * cosine**2 / _TOTAL_MASS)
        )
        x_acceleration = (
            temp - _POLE_MASS_LENGTH * theta_acceleration * cosine / _TOTAL_MASS
        )

        # Gymnasium's explicit Euler order updates positions from old velocities.
        x += _EULER_STEP_SECONDS * x_dot
        x_dot += _EULER_STEP_SECONDS * x_acceleration
        theta += _EULER_STEP_SECONDS * theta_dot
        theta_dot += _EULER_STEP_SECONDS * theta_acceleration

        if abs(x) > _POSITION_THRESHOLD or abs(theta) > _ANGLE_THRESHOLD_RADIANS:
            return encode_state((x, x_dot, theta, theta_dot)), True

    return encode_state((x, x_dot, theta, theta_dot)), False


def transition(state: int, done: int, action: int) -> tuple[int, int, int]:
    """Return the finite-state result of one CartPole-like action hold.

    Action 0 applies ``-10 N`` and action 1 applies ``+10 N`` for five explicit
    Euler steps of ``0.02 s``. Each active macro step earns reward 1, including
    the step that first crosses a failure threshold. An already-done state is
    absorbing and earns zero.

    Args:
        state: Packed current state in the range 0 through 255.
        done: Terminal flag, either zero or one.
        action: Force direction, either zero or one.

    Returns:
        ``(next_state, next_done, reward)``. The reward is a single bit.

    Raises:
        ValueError: If a state or bit argument is invalid.
    """
    _validate_state(state)
    _validate_bit("done", done)
    _validate_bit("action", action)
    if done:
        return state, 1, 0

    next_state, failed = _euler_hold(state, action)
    return next_state, int(failed), 1


@lru_cache(maxsize=1)
def _anf_plan() -> tuple[int, tuple[tuple[int, ...], ...]]:
    """Build shared-prefix ANF coefficients for active transition outputs.

    The nine input variables are the eight packed state bits followed by the
    action bit. Output functions are the eight next-state XOR deltas followed
    by the failure flag. The active guard ``not done`` is handled as a root
    literal in the circuit rather than as another ANF variable.

    Returns:
        A pair containing the count of nonempty trie nodes and, for each
        nonempty subset mask, the output-function indices with coefficient 1.
    """
    truth_tables = [[0] * (1 << _STATE_VARIABLES) for _ in range(_OUTPUT_FUNCTIONS)]
    for input_pattern in range(1 << _STATE_VARIABLES):
        state = input_pattern & 0xFF
        action = (input_pattern >> _STATE_WIDTH) & 1
        next_state, next_done, _ = transition(state, 0, action)
        output_values = [
            ((next_state ^ state) >> bit_index) & 1 for bit_index in range(_STATE_WIDTH)
        ]
        output_values.append(next_done)
        for output_index, value in enumerate(output_values):
            truth_tables[output_index][input_pattern] = value

    # The in-place Boolean Mobius transform converts truth tables to ANF.
    for variable_index in range(_STATE_VARIABLES):
        bit = 1 << variable_index
        for output_table in truth_tables:
            for pattern in range(1 << _STATE_VARIABLES):
                if pattern & bit:
                    output_table[pattern] ^= output_table[pattern ^ bit]

    outputs_by_mask: list[tuple[int, ...]] = []
    needed_masks: set[int] = set()
    for mask in range(1 << _STATE_VARIABLES):
        outputs = tuple(
            output_index
            for output_index, table in enumerate(truth_tables)
            if table[mask]
        )
        outputs_by_mask.append(outputs)
        if outputs:
            needed_masks.update(_prefix_masks(mask))

    return len(needed_masks), tuple(outputs_by_mask)


def _toggle_anf_outputs(
    circuit: QuantumCircuit,
    active: _Bit,
    variables: Sequence[_Bit],
    outputs: Sequence[_Bit],
    scratch: Sequence[_Bit],
) -> None:
    """Apply the multi-output ANF using a depth-first clean scratch trie."""
    _, outputs_by_mask = _anf_plan()
    needed_masks: set[int] = set()
    for mask, function_outputs in enumerate(outputs_by_mask):
        if function_outputs:
            needed_masks.update(_prefix_masks(mask))

    root_outputs = outputs_by_mask[0]
    for function_index in root_outputs:
        circuit.cx(active, outputs[function_index])

    def visit(parent_mask: int, depth: int) -> None:
        last_variable = parent_mask.bit_length() - 1
        for variable_index in range(last_variable + 1, _STATE_VARIABLES):
            child_mask = parent_mask | (1 << variable_index)
            if child_mask not in needed_masks:
                continue

            parent = active if depth == 0 else scratch[depth - 1]
            child = scratch[depth]
            variable = variables[variable_index]
            circuit.ccx(parent, variable, child)
            for function_index in outputs_by_mask[child_mask]:
                circuit.cx(child, outputs[function_index])
            visit(child_mask, depth + 1)
            circuit.ccx(parent, variable, child)

    visit(0, 0)


def append_transition(
    circuit: QuantumCircuit,
    state: Sequence[_Bit],
    done: _Bit,
    action: _Bit,
    next_state: Sequence[_Bit],
    next_done: _Bit,
    reward: _Bit,
    scratch: Sequence[_Bit],
) -> None:
    """Append the input-preserving CartPole transition oracle.

    The eight-bit current state and the action, done, and output registers are
    preserved or updated by ordinary X, CNOT, and Toffoli gates. The eight
    ``next_state`` bits are least-significant-bit first. The output registers
    and first nine scratch bits must start at zero. The operation XORs the
    transition result into the outputs, then returns all scratch bits to zero.

    Args:
        circuit: Circuit to extend.
        state: Eight current-state qubits, least-significant-bit first.
        done: Current terminal flag.
        action: Force-direction input bit.
        next_state: Eight clean next-state output qubits, least-significant-bit
            first.
        next_done: Clean next-terminal-flag output qubit.
        reward: Clean reward output qubit.
        scratch: At least nine clean workspace qubits. Extra qubits are unused.

    Raises:
        ValueError: If either state sequence has the wrong length or fewer than
            nine scratch qubits are supplied.
    """
    if len(state) != _STATE_WIDTH:
        raise ValueError("state must contain eight qubits in LSB-first order")
    if len(next_state) != _STATE_WIDTH:
        raise ValueError("next_state must contain eight qubits in LSB-first order")
    if len(scratch) < _ANF_SCRATCH:
        raise ValueError("scratch must contain at least nine clean qubits")

    workspace = scratch[:_ANF_SCRATCH]

    # Start with next_state=state and next_done=done. Active transition outputs
    # are then XORed into these values as state deltas and a failure flag.
    for input_bit, output_bit in zip(state, next_state, strict=True):
        circuit.cx(input_bit, output_bit)
    circuit.cx(done, next_done)

    # Temporarily turn done into the active flag, so the ANF is guarded by !done.
    circuit.x(done)
    circuit.cx(done, reward)
    _toggle_anf_outputs(
        circuit,
        active=done,
        variables=(*state, action),
        outputs=(*next_state, next_done),
        scratch=workspace,
    )
    circuit.x(done)


def model_spec() -> dict[str, Any]:
    """Return a JSON-compatible description of the finite CartPole model.

    The record distinguishes the underlying Gymnasium equations from this
    project's coarse state grid, action hold, reward, and start distributions.
    It also includes deterministic ANF network counts for circuit reporting.

    Returns:
        A new dictionary containing model constants and source provenance.
    """
    node_count, outputs_by_mask = _anf_plan()
    coefficient_count = sum(len(outputs) for outputs in outputs_by_mask)
    return {
        "name": "qpu-resident-finite-cartpole-v1",
        "state_encoding": {
            "width_bits": _STATE_WIDTH,
            "field_order_lsb_first": list(_VARIABLE_NAMES),
            "field_width_bits": 2,
            "centers": {
                name: {
                    "values": list(_STATE_CENTERS[index]),
                    "unit": _VARIABLE_UNITS[index],
                }
                for index, name in enumerate(_VARIABLE_NAMES)
            },
            "quantization": "nearest center; ties go to the lower center index",
        },
        "physics": {
            "source": _PHYSICS_SOURCE,
            "integrator": "explicit Euler",
            "cart_mass_kg": _CART_MASS,
            "pole_mass_kg": _POLE_MASS,
            "pole_half_length_m": _POLE_HALF_LENGTH,
            "gravity_m_per_s2": _GRAVITY,
            "force_magnitude_n": _FORCE_MAGNITUDE,
            "euler_step_seconds": _EULER_STEP_SECONDS,
            "action_hold_euler_steps": _ACTION_HOLD_STEPS,
            "action_hold_seconds": _EULER_STEP_SECONDS * _ACTION_HOLD_STEPS,
            "termination_position_abs_gt_m": _POSITION_THRESHOLD,
            "termination_angle_abs_gt_rad": _ANGLE_THRESHOLD_RADIANS,
            "equations": {
                "temp": (
                    "(force + pole_mass * half_length * theta_dot^2 * "
                    "sin(theta)) / total_mass"
                ),
                "theta_acceleration": (
                    "(gravity * sin(theta) - cos(theta) * temp) / "
                    "(half_length * (4/3 - pole_mass * cos(theta)^2 / total_mass))"
                ),
                "x_acceleration": (
                    "temp - pole_mass * half_length * theta_acceleration * "
                    "cos(theta) / total_mass"
                ),
                "euler_order": (
                    "x, theta use old velocities; then velocities use accelerations"
                ),
            },
        },
        "action_force_n": {"0": -_FORCE_MAGNITUDE, "1": _FORCE_MAGNITUDE},
        "reward": {
            "active_step": 1,
            "includes_failure_step": True,
            "absorbing_done_step": 0,
        },
        "initial_state_codes": {
            "train": list(initial_state_codes("train")),
            "eval": list(initial_state_codes("eval")),
            "probability": "uniform over the listed codes",
        },
        "circuit_oracle": {
            "method": "shared-prefix algebraic normal form",
            "anf_variable_count": _STATE_VARIABLES,
            "shared_nonempty_prefix_nodes": node_count,
            "nonzero_output_coefficients": coefficient_count,
            "clean_scratch_qubits_required": _ANF_SCRATCH,
            "xor_outputs": True,
            "preserves_inputs": True,
        },
        "limitations": [
            "This is an eight-bit finite-state approximation, not "
            "standard CartPole-v1.",
            "The two-center-per-variable reset support is a balanced "
            "discrete abstraction, not a continuous Gymnasium reset sample.",
            "Quantization can change trajectories. This model does not "
            "establish that standard CartPole-v1 is solved.",
        ],
    }
