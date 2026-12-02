"""Shared 7-condition benchmark specification for JAX CPU, Aer, and IBM QPU."""

from __future__ import annotations

import base64
import hashlib
import io
import platform
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

from qiskit import QuantumCircuit, qasm3, qpy

from qpu_rl.large_circuit import LargeExperiment, build_large_circuit
from qpu_rl.large_reference import expected_metrics

SHOTS = 1024
SEED = 1729
OPT_LEVEL = 3
IBM_BACKEND = "ibm_fez"


@dataclass(frozen=True)
class BenchmarkCondition:
    """One shared workload condition executed on every backend."""

    condition_id: str
    label: str
    system_qubits: int
    episodes: int
    policy_bits: int = 1
    learning_enabled: bool = True

    def to_experiment(self) -> LargeExperiment:
        """Convert this benchmark condition to a ``LargeExperiment``."""
        return LargeExperiment(
            system_qubits=self.system_qubits,
            episodes=self.episodes,
            policy_bits=self.policy_bits,
            learning_enabled=self.learning_enabled,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


CONDITIONS: tuple[BenchmarkCondition, ...] = (
    BenchmarkCondition("n2_k0", "N=2, K=0 (baseline)", system_qubits=2, episodes=0),
    BenchmarkCondition("n2_k1", "N=2, K=1", system_qubits=2, episodes=1),
    BenchmarkCondition("n2_k2", "N=2, K=2", system_qubits=2, episodes=2),
    BenchmarkCondition("n2_k4", "N=2, K=4", system_qubits=2, episodes=4),
    BenchmarkCondition(
        "n2_k4_frozen",
        "N=2, K=4 (frozen control)",
        system_qubits=2,
        episodes=4,
        learning_enabled=False,
    ),
    BenchmarkCondition("n3_k0", "N=3, K=0 (baseline)", system_qubits=3, episodes=0),
    BenchmarkCondition("n3_k2", "N=3, K=2", system_qubits=3, episodes=2),
)

CONDITIONS_BY_ID: dict[str, BenchmarkCondition] = {
    condition.condition_id: condition for condition in CONDITIONS
}


def build_condition_circuit(condition: BenchmarkCondition) -> QuantumCircuit:
    """Build the uncompiled logical circuit for a benchmark condition."""
    return build_large_circuit(condition.to_experiment())


def exact_reference(condition: BenchmarkCondition) -> dict[str, Any]:
    """Compute exact rational and float expectations for a benchmark condition."""
    exp = condition.to_experiment()
    raw = expected_metrics(
        exp.system_qubits,
        exp.episodes,
        good_actions=exp.labels,
        learning_enabled=exp.learning_enabled,
        invert_reward=exp.invert_reward,
        policy_bits=exp.policy_bits,
    )
    global_fidelity = float(Fraction(str(raw["global_fidelity"])))
    all_edges_correct = float(Fraction(str(raw["all_edges_correct_probability"])))
    per_edge = [
        float(Fraction(str(value))) for value in raw["per_edge_correct_probability"]
    ]
    return {
        "global_fidelity_exact": raw["global_fidelity"],
        "global_fidelity": global_fidelity,
        "all_edges_correct_exact": raw["all_edges_correct_probability"],
        "all_edges_correct": all_edges_correct,
        "mean_edge_correct": sum(per_edge) / len(per_edge),
        "per_edge_correct": per_edge,
        "good_actions": list(exp.labels),
    }


def export_qasm3(circuit: QuantumCircuit) -> str:
    """Serialize a circuit to an OpenQASM 3.0 string."""
    return qasm3.dumps(circuit)


def export_qpy_b64(circuit: QuantumCircuit) -> str:
    """Serialize a circuit to a base64-encoded QPY binary string."""
    buf = io.BytesIO()
    qpy.dump(circuit, buf)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def machine_metadata() -> dict[str, Any]:
    """Collect host platform metadata for provenance."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }
