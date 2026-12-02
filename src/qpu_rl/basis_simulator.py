"""Bit-packed simulator for audited, phase-free basis-state circuits.

The simulator follows computational-basis trajectories. A Hadamard is allowed
only as a fresh, audited random coin. This backend is an ideal algorithm
reference; it does not model quantum coherence, noise, or hardware behavior.
"""

from __future__ import annotations

import time
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, Measure, Reset
from qiskit.circuit.library import CCXGate, CSwapGate, CXGate, HGate, SwapGate, XGate
from qiskit.primitives import BackendSamplerV2
from qiskit.providers import BackendV2, JobV1, Options
from qiskit.providers.jobstatus import JobStatus
from qiskit.result import Result
from qiskit.transpiler import Target

_ALLOWED_GATES = frozenset({"x", "cx", "ccx", "swap", "cswap", "h"})
_ALLOWED_NONUNITARY = frozenset({"measure", "reset", "barrier"})
_SUPPORTED_OPERATIONS = frozenset(_ALLOWED_GATES | _ALLOWED_NONUNITARY)
_STANDARD_CLASSES = {
    "x": XGate,
    "cx": CXGate,
    "ccx": CCXGate,
    "swap": SwapGate,
    "cswap": CSwapGate,
    "h": HGate,
    "reset": Reset,
    "measure": Measure,
    "barrier": Barrier,
}
_SIMULATOR_VERSION = "1.0"


@dataclass(frozen=True)
class BasisAudit:
    """Static proof summary for a circuit accepted by this simulator."""

    operation_count: int
    hadamard_coin_roots: tuple[int, ...]
    measured_qubits: tuple[int, ...]
    reset_qubits: tuple[int, ...]
    peak_dependency_count: int
    supported_operations: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Return true for an audit object, which only exists after acceptance."""
        return True

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-safe audit summary."""
        return {
            "passed": self.passed,
            "operation_count": self.operation_count,
            "hadamard_coin_roots": list(self.hadamard_coin_roots),
            "measured_qubits": list(self.measured_qubits),
            "reset_qubits": list(self.reset_qubits),
            "peak_dependency_count": self.peak_dependency_count,
            "supported_operations": list(self.supported_operations),
            "policy": (
                "H is sampled as a fresh independent basis coin. Coin roots may "
                "control reversible classical gates, but may not be targets or "
                "swap operands before reset or Z measurement."
            ),
        }


def audit_basis_circuit(circuit: QuantumCircuit) -> BasisAudit:
    """Reject circuits outside the audited reversible-basis gate subset.

    Coin roots track the random variables introduced by Hadamards. Dependencies
    propagate from controls to targets. A root can control classical reversible
    gates and can be toggled with X. It cannot receive information through a
    controlled-gate target or participate in a swap before reset or measurement.

    Args:
        circuit: Circuit to audit before any trajectory is simulated.

    Returns:
        Counts and coin dependency details for the accepted circuit.

    Raises:
        TypeError: If ``circuit`` is not a :class:`QuantumCircuit`.
        ValueError: If the circuit contains unsupported gates, control flow,
            classical conditions, unresolved parameters, or Hadamard interference.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit")
    if circuit.parameters:
        raise ValueError("parameterized circuits are not supported")
    if circuit.global_phase != 0:
        raise ValueError("nonzero circuit global phase is not supported")

    dependencies: list[set[int]] = [set() for _ in range(circuit.num_qubits)]
    live_roots: set[int] = set()
    root_history: set[int] = set()
    measured_qubits: set[int] = set()
    reset_qubits: set[int] = set()
    peak_dependency_count = 0

    for instruction in circuit.data:
        operation = instruction.operation
        name = operation.name
        qubits = tuple(circuit.find_bit(qubit).index for qubit in instruction.qubits)
        clbits = tuple(circuit.find_bit(bit).index for bit in instruction.clbits)
        if name not in _SUPPORTED_OPERATIONS:
            raise ValueError(f"unsupported operation {name!r}")
        if operation.base_class is not _STANDARD_CLASSES[name]:
            raise ValueError(f"unsupported custom implementation of {name!r}")
        if getattr(operation, "condition", None) is not None:
            raise ValueError("classically conditioned instructions are not supported")
        if name == "barrier":
            continue
        expected_width = {
            "x": 1,
            "h": 1,
            "reset": 1,
            "measure": 1,
            "cx": 2,
            "ccx": 3,
            "swap": 2,
            "cswap": 3,
        }[name]
        if len(qubits) != expected_width:
            raise ValueError(
                f"operation {name!r} has {len(qubits)} qubits; "
                f"expected {expected_width}"
            )
        if name in _ALLOWED_GATES and operation.params:
            raise ValueError(f"parameterized gate {name!r} is not supported")

        if name == "h":
            qubit = qubits[0]
            if dependencies[qubit]:
                raise ValueError(
                    f"Hadamard on qubit {qubit} has untraced coin dependencies"
                )
            if qubit in live_roots:
                raise ValueError(
                    f"Hadamard coin on qubit {qubit} can interfere with a live coin"
                )
            live_roots.add(qubit)
            root_history.add(qubit)
            dependencies[qubit].add(qubit)
        elif name == "x":
            pass
        elif name == "cx":
            control, target = qubits
            _reject_live_root_target(target, live_roots, name)
            dependencies[target].update(dependencies[control])
        elif name == "ccx":
            control_a, control_b, target = qubits
            _reject_live_root_target(target, live_roots, name)
            dependencies[target].update(dependencies[control_a])
            dependencies[target].update(dependencies[control_b])
        elif name == "swap":
            left, right = qubits
            _reject_live_root_swap((left, right), live_roots, name)
            dependencies[left], dependencies[right] = (
                dependencies[right],
                dependencies[left],
            )
        elif name == "cswap":
            control, left, right = qubits
            _reject_live_root_swap((left, right), live_roots, name)
            merged = dependencies[left] | dependencies[right] | dependencies[control]
            dependencies[left] = set(merged)
            dependencies[right] = set(merged)
        elif name == "reset":
            qubit = qubits[0]
            if qubit in live_roots:
                _clear_coin_root(qubit, dependencies, live_roots)
            else:
                dependencies[qubit].clear()
            reset_qubits.add(qubit)
        elif name == "measure":
            qubit = qubits[0]
            if len(clbits) != 1:
                raise ValueError("measurement must target one classical bit")
            if qubit in live_roots:
                _clear_coin_root(qubit, dependencies, live_roots)
            else:
                dependencies[qubit].clear()
            measured_qubits.add(qubit)

        current_dependency_count = max(
            (len(dependency_set) for dependency_set in dependencies), default=0
        )
        peak_dependency_count = max(peak_dependency_count, current_dependency_count)

    return BasisAudit(
        operation_count=len(circuit.data),
        hadamard_coin_roots=tuple(sorted(root_history)),
        measured_qubits=tuple(sorted(measured_qubits)),
        reset_qubits=tuple(sorted(reset_qubits)),
        peak_dependency_count=peak_dependency_count,
        supported_operations=tuple(sorted(_SUPPORTED_OPERATIONS)),
    )


def _reject_live_root_target(target: int, live_roots: set[int], gate_name: str) -> None:
    if target in live_roots:
        raise ValueError(
            f"live Hadamard coin root {target} cannot be a {gate_name} target"
        )


def _reject_live_root_swap(
    qubits: Sequence[int], live_roots: set[int], gate_name: str
) -> None:
    for qubit in qubits:
        if qubit in live_roots:
            raise ValueError(
                f"live Hadamard coin root {qubit} cannot be a {gate_name} operand"
            )


def _clear_coin_root(
    root: int, dependencies: list[set[int]], live_roots: set[int]
) -> None:
    live_roots.remove(root)
    for dependency_set in dependencies:
        dependency_set.discard(root)


def _validate_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_seed(seed: int | None) -> None:
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed_simulator must be an integer or None")
    if seed < 0:
        raise ValueError("seed_simulator must be nonnegative")


class _CompletedBasisJob(JobV1):
    """Synchronous completed Qiskit job wrapping a Result object."""

    _async = False

    def __init__(self, backend: BasisTrajectorySimulator, result: Result) -> None:
        super().__init__(backend, uuid.uuid4().hex)
        self._result = result

    def submit(self) -> None:
        """Return immediately because execution completed in ``Backend.run``."""

    def result(self, timeout: float | None = None) -> Result:
        """Return the completed simulator result."""
        del timeout
        return self._result

    def status(self) -> JobStatus:
        """Return the completed job status."""
        return JobStatus.DONE


class BasisTrajectorySimulator(BackendV2):
    """A Qiskit backend for audited basis-state reversible circuits.

    The simulator stores one 64-bit word per 64 shots and qubit. It supports X,
    CX, CCX, SWAP, CSWAP, reset, Z-basis measurement, barriers, and audited H
    coins. It intentionally rejects phase gates, arbitrary rotations, state
    initialization, control flow, and unsafe Hadamard interference.

    Args:
        num_qubits: Maximum width accepted by this backend.
        seed: Default simulator seed. A per-run ``seed_simulator`` overrides it.
        name: Backend name shown in Qiskit result metadata.
    """

    def __init__(
        self,
        num_qubits: int = 156,
        seed: int = 1729,
        name: str = "basis_trajectory_simulator",
    ) -> None:
        _validate_positive_integer("num_qubits", num_qubits)
        _validate_seed(seed)
        self._num_qubits = num_qubits
        self._seed = seed
        self._submission_count = 0
        self._last_audits: tuple[BasisAudit, ...] = ()
        target = Target(
            description="Audited phase-free basis trajectory simulator",
            num_qubits=num_qubits,
        )
        for instruction in (
            XGate(),
            CXGate(),
            CCXGate(),
            SwapGate(),
            CSwapGate(),
            HGate(),
            Measure(),
            Reset(),
            Barrier(num_qubits),
        ):
            target.add_instruction(instruction, properties=None)
        self._target = target
        super().__init__(
            name=name,
            description="Bit-packed simulator for audited basis circuits",
            backend_version=_SIMULATOR_VERSION,
        )

    @property
    def target(self) -> Target:
        """Return the backend's instruction target."""
        return self._target

    @property
    def max_circuits(self) -> int | None:
        """Return ``None`` because the backend accepts any circuit batch size."""
        return None

    @property
    def submission_count(self) -> int:
        """Return the number of direct backend submissions."""
        return self._submission_count

    @property
    def last_audits(self) -> tuple[BasisAudit, ...]:
        """Return the static audits from the most recent batch submission."""
        return self._last_audits

    @classmethod
    def _default_options(cls) -> Options:
        """Return default shot and seed options."""
        return Options(shots=1024, seed_simulator=None, memory=True)

    def run(self, run_input: Any, **options: Any) -> JobV1:
        """Audit and synchronously execute one or more circuits.

        Args:
            run_input: One circuit or a sequence of circuits.
            **options: Supported options are ``shots``, ``seed_simulator``, and
                ``memory``.

        Returns:
            A completed Qiskit job.

        Raises:
            TypeError: If an option has an invalid type.
            ValueError: If a circuit is unsupported or exceeds backend capacity.
        """
        allowed_options = {"shots", "seed_simulator", "memory"}
        unknown_options = set(options) - allowed_options
        if unknown_options:
            raise ValueError(f"unsupported run option(s): {sorted(unknown_options)}")
        shots = options.get("shots", self.options.shots)
        if shots is None:
            shots = self.options.shots
        _validate_positive_integer("shots", shots)
        seed = options.get("seed_simulator", self._seed)
        _validate_seed(seed)
        memory = options.get("memory", True)
        if not isinstance(memory, bool):
            raise TypeError("memory must be a boolean")
        if seed is None:
            seed = self._seed

        circuits = _normalize_circuits(run_input)
        if not circuits:
            raise ValueError("run_input must contain at least one circuit")
        for circuit in circuits:
            if circuit.num_qubits > self._num_qubits:
                raise ValueError(
                    f"circuit has {circuit.num_qubits} qubits; backend capacity is "
                    f"{self._num_qubits}"
                )
        # Audit the full batch once before executing any circuit in it.
        audits = [audit_basis_circuit(circuit) for circuit in circuits]
        self._last_audits = tuple(audits)

        self._submission_count += 1
        results = [
            self._simulate_result(circuit, shots, seed + index, memory, audit=audit)
            for index, (circuit, audit) in enumerate(zip(circuits, audits, strict=True))
        ]
        result = Result.from_dict(
            {
                "backend_name": self.name,
                "backend_version": _SIMULATOR_VERSION,
                "job_id": uuid.uuid4().hex,
                "success": True,
                "results": results,
                "status": "COMPLETED",
            }
        )
        return _CompletedBasisJob(self, result)

    def _simulate_result(
        self,
        circuit: QuantumCircuit,
        shots: int,
        seed: int,
        memory: bool,
        *,
        audit: BasisAudit | None = None,
    ) -> dict[str, object]:
        """Execute one pre-audited circuit and return one Qiskit experiment."""
        resolved_audit = audit if audit is not None else audit_basis_circuit(circuit)
        started = time.perf_counter()
        rng = np.random.Generator(np.random.Philox(seed))
        words = (shots + 63) // 64
        remainder = shots % 64
        valid_mask = (
            np.uint64((1 << remainder) - 1)
            if remainder
            else np.uint64(0xFFFFFFFFFFFFFFFF)
        )
        valid_words = _valid_words(words, shots)
        state = np.zeros((self._num_qubits, words), dtype=np.uint64)
        classical = np.zeros((circuit.num_clbits, words), dtype=np.uint64)

        for instruction in circuit.data:
            operation = instruction.operation
            name = operation.name
            qubits = tuple(
                circuit.find_bit(qubit).index for qubit in instruction.qubits
            )
            clbits = tuple(circuit.find_bit(bit).index for bit in instruction.clbits)
            if name == "barrier":
                continue
            if name == "h":
                coin = rng.bit_generator.random_raw(words).astype(np.uint64, copy=False)
                coin[-1] &= valid_mask
                state[qubits[0]] = coin
            elif name == "x":
                state[qubits[0]] ^= valid_words
            elif name == "cx":
                control, target = qubits
                state[target] ^= state[control]
            elif name == "ccx":
                control_a, control_b, target = qubits
                state[target] ^= state[control_a] & state[control_b]
            elif name == "swap":
                left, right = qubits
                state[[left, right]] = state[[right, left]]
            elif name == "cswap":
                control, left, right = qubits
                difference = (state[left] ^ state[right]) & state[control]
                state[left] ^= difference
                state[right] ^= difference
            elif name == "reset":
                state[qubits[0]].fill(0)
            elif name == "measure":
                classical[clbits[0]] = state[qubits[0]]

        memory_values = _pack_classical_memory(classical, shots, circuit.num_clbits)
        counts = Counter(memory_values)
        experiment_data: dict[str, object] = {
            "counts": {hex(value): count for value, count in counts.items()}
        }
        if memory:
            experiment_data["memory"] = [hex(value) for value in memory_values]
        elapsed = time.perf_counter() - started
        header = {
            "name": circuit.name,
            "memory_slots": circuit.num_clbits,
            "creg_sizes": [
                [register.name, register.size] for register in circuit.cregs
            ],
            "qreg_sizes": [
                [register.name, register.size] for register in circuit.qregs
            ],
            "basis_audit": resolved_audit.as_dict(),
        }
        return {
            "shots": shots,
            "success": True,
            "data": experiment_data,
            "header": header,
            "metadata": {
                "execution_seconds": elapsed,
                "simulator": "bit-packed computational-basis trajectories",
                "simulator_seed": seed,
            },
        }


def _normalize_circuits(run_input: Any) -> list[QuantumCircuit]:
    if isinstance(run_input, QuantumCircuit):
        return [run_input]
    if isinstance(run_input, Sequence) and all(
        isinstance(circuit, QuantumCircuit) for circuit in run_input
    ):
        return list(run_input)
    raise TypeError("run_input must be a QuantumCircuit or a sequence of circuits")


def _valid_words(words: int, shots: int) -> np.ndarray:
    result = np.full(words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    remainder = shots % 64
    if remainder:
        result[-1] = np.uint64((1 << remainder) - 1)
    return result


def _pack_classical_memory(
    classical: np.ndarray, shots: int, num_clbits: int
) -> list[int]:
    """Pack little-endian clbits into one Python integer per shot."""
    if num_clbits == 0:
        return [0] * shots
    packed = [0] * shots
    for clbit in range(num_clbits):
        words = classical[clbit]
        for word_index, raw_word in enumerate(words):
            word = int(raw_word)
            if not word:
                continue
            base_shot = word_index * 64
            while word:
                least_bit = word & -word
                bit_offset = least_bit.bit_length() - 1
                shot = base_shot + bit_offset
                if shot < shots:
                    packed[shot] |= 1 << clbit
                word ^= least_bit
    return packed


def execute_basis_simulator(
    circuit: QuantumCircuit,
    *,
    shots: int = 128,
    seed: int = 1729,
) -> dict[str, object]:
    """Submit one circuit through Qiskit's BackendSamplerV2 and report results.

    The circuit is statically audited before any trajectory is executed. The
    result includes output-register counts and shot-ordered bitstrings. Hadamard
    calls consume independent Philox-generated Bernoulli bits in circuit order,
    so the same circuit, seed, and shot count provide common random numbers for
    paired ideal comparisons. This is not a physical-noise or hardware model.

    Args:
        circuit: Circuit with a classical register named ``out``.
        shots: Positive number of independent trajectories.
        seed: Nonnegative simulator seed.

    Returns:
        A JSON-safe report containing counts, output-register bitstrings,
        resource counts, timing, and the static coin audit.

    Raises:
        TypeError: If ``shots`` or ``seed`` has an invalid type.
        ValueError: If the circuit has no ``out`` register or fails the audit.
    """
    _validate_positive_integer("shots", shots)
    _validate_seed(seed)
    if seed is None:
        raise TypeError("seed must be a nonnegative integer")
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("circuit must be a QuantumCircuit")
    if "out" not in {register.name for register in circuit.cregs}:
        raise ValueError("circuit must have a classical register named 'out'")
    backend = BasisTrajectorySimulator(num_qubits=156, seed=seed)
    sampler = BackendSamplerV2(
        backend=backend,
        options={"default_shots": shots, "seed_simulator": seed},
    )
    started = time.perf_counter()
    primitive_result = sampler.run([circuit], shots=shots).result()
    elapsed = time.perf_counter() - started
    audit = backend.last_audits[0]
    pub_result = primitive_result[0]
    try:
        out_bits = pub_result.data.out
    except AttributeError as error:
        raise ValueError(
            "Sampler result does not contain the 'out' register"
        ) from error
    bitstrings = out_bits.get_bitstrings()
    counts = out_bits.get_counts()
    gate_counts = Counter(instruction.operation.name for instruction in circuit.data)
    active = sorted(
        {
            circuit.find_bit(qubit).index
            for instruction in circuit.data
            for qubit in instruction.qubits
        }
    )
    return {
        "backend": backend.name,
        "shots": shots,
        "seed": seed,
        "sampler_submissions": backend.submission_count,
        "sampler": "qiskit.primitives.BackendSamplerV2",
        "counts": counts,
        "shot_memory": bitstrings,
        "execution_seconds": elapsed,
        "simulator_version": _SIMULATOR_VERSION,
        "qiskit_version": _qiskit_version(),
        "rng_policy": (
            "Hadamard calls consume independent Philox-generated Bernoulli bits "
            "in circuit order; same circuit, seed, and shots are reproducible."
        ),
        "basis_audit": audit.as_dict(),
        "host_training_feedback_calls": 0,
        "simulator": {
            "method": "audited bit-packed basis trajectories",
            "quantum_coin_audit_passed": True,
            "phase_interference_supported": False,
            "noise": None,
            "limitation": (
                "Restricted ideal simulator; general quantum circuits are rejected."
            ),
        },
        "resources": {
            "qubits": circuit.num_qubits,
            "width": circuit.num_qubits,
            "active_qubits": len(active),
            "active_qubit_indices": active,
            "classical_bits": circuit.num_clbits,
            "operation_count": len(circuit.data),
            "operations": dict(sorted(gate_counts.items())),
            "two_qubit_gates": gate_counts["cx"] + gate_counts["swap"],
            "three_qubit_gates": gate_counts["ccx"] + gate_counts["cswap"],
            "depth": circuit.depth(),
            "gate_counts": dict(sorted(gate_counts.items())),
        },
        "interpretation": (
            "Ideal algorithm reference for audited phase-free basis circuits. "
            "No quantum coherence, noise, or physical hardware behavior is modeled."
        ),
    }


def _qiskit_version() -> str:
    from qiskit import __version__

    return __version__
