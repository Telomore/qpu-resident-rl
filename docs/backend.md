# IBM target simulator assessment

`execute_target_simulator` compiles a circuit against the bundled `FakeTorino`
target. It then runs that compiled circuit with Aer and the local Runtime
Sampler. It does not use an IBM account, access a network service, or submit a
QPU job.

The transpiled circuit has the fake target's physical width of 133 qubits.
Execution uses Aer `matrix_product_state`, which represents this low-entanglement
circuit without allocating a dense 133-qubit state vector. The report records
the full width and the active qubits.

With `noisy=True`, the simulator uses
`NoiseModel.from_backend(FakeTorino())`. The report includes the calibration
snapshot date and a SHA-256 digest of the snapshot properties. This is a
gate-based model of calibrated gate, reset, and readout noise. It does not
schedule the circuit or model relaxation during idle periods. It does not
predict hardware performance.

Use an `out` classical register so the Sampler report can return its counts:

```python
from qpu_rl.target_validation import execute_target_simulator

assessment = execute_target_simulator(circuit, shots=256, seed=1729, noisy=True)
counts = assessment["counts"]
```

Set `noisy=False` to run the same deterministic target compilation seed without
the backend-derived noise model. This supports an ideal-versus-noisy simulation
comparison. The report includes a QPY SHA-256 digest of the compiled circuit.
The digest can confirm that repeated runs with the same input and transpiler
seed used the same compiled circuit. Both outputs remain simulated results.

## Pilot evidence

The pilot artifacts are in `results/target_pilots/`. The K=0 and K=4 ideal
target runs each used 32 shots and compiled to instructions supported by the
fake target. The circuits had physical width 133 and 20/22 active qubits.
K=0 had a
1.0 trajectory agreement in this ideal simulation. These small samples are
engineering checks. They are not empirical findings.

The K=0 full FakeTorino-noise run did not return counts within the allotted
runtime. It was stopped before 180 seconds. The K=4 full-noise run was not
started because the K=0 run was slow. Full-calibration-noise behavior remains
unvalidated. The separate gate-error-free sensitivity runs must not be treated
as validation of this full backend noise model.

After `uv sync`, reproduce the two ideal pilot reports with:

```bash
uv run python - <<'PY'
import json
from pathlib import Path

from qpu_rl.circuit import Experiment, build_circuit
from qpu_rl.execution import summarize_counts
from qpu_rl.target_validation import execute_target_simulator

for episodes in (0, 4):
    config = Experiment(episodes=episodes)
    circuit = build_circuit(config)
    assessment = execute_target_simulator(
        circuit, shots=32, seed=1729, noisy=False
    )
    report = {
        "config": circuit.metadata["experiment"],
        "assessment": assessment,
        "summary": summarize_counts(assessment["counts"], config.task),
    }
    path = Path("results/target_pilots") / f"k{episodes}_ideal.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
PY
```
