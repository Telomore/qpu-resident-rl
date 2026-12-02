# Validation report

Date: 2026-11-04. Project version: 0.2.0.

All measured outcomes below are simulated. No quantum hardware was used.
The environment, policy, table, and updates execute inside each circuit.
Each shot is an independent complete training run.
Superseded pilot observations are listed in `preliminary-runs.md`.

## Ideal learning and causal controls

The main suite used 512 shots per condition and seed 1729. The exact
reference propagates rational probabilities independently of circuit code.
All recorded ideal evaluation trajectories matched the frozen task.

| Series | Episodes | Labels | Sample mean | Exact mean | Joint TV |
| --- | ---: | --- | ---: | ---: | ---: |
| learning | 0 | 0/1 | 1.2891 | 1.2500 | 0.0156 |
| learning | 1 | 0/1 | 1.3359 | 1.3125 | 0.0430 |
| learning | 2 | 0/1 | 1.3887 | 1.3281 | 0.0527 |
| learning | 4 | 0/1 | 1.5547 | 1.5479 | 0.0527 |
| learning | 8 | 0/1 | 2.0000 | 2.0339 | 0.0671 |
| learning | 16 | 0/1 | 2.5742 | 2.6355 | 0.0307 |
| frozen | 16 | 0/1 | 1.2285 | 1.2500 | 0.0312 |
| no_bootstrap | 16 | 0/1 | 1.0000 | 1.0000 | 0.0071 |
| permutation | 4 | 0/0 | 1.5762 | 1.5479 | 0.0371 |
| permutation | 4 | 1/0 | 1.5938 | 1.5479 | 0.0312 |
| permutation | 4 | 1/1 | 1.5039 | 1.5479 | 0.0635 |

Returns use dimensionless task points. TV is total variation between
sampled and exact joint final-Q/return distributions. It is a numerical
diagnostic, not a hardware fidelity measure.

![Simulated learning and controls](../assets/learning.png)

The learning curve supports the placement demonstration in ideal
simulation. Frozen-table and no-bootstrap results support learning and
delayed credit propagation. They do not establish quantum advantage.

## IBM target resource assessment

The bundled FakeTorino snapshot is dated 2025-02-26. It is historical,
not a current live calibration. Every compiled instruction passed target
support checks. Duration estimates omit controller latency and additional
server operations. They are lower bounds, not measured hardware times.

| Episodes | Active qubits | Two-qubit gates | Depth | Duration lower bound (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 20 | 3377 | 7684 | 0.294 |
| 1 | 22 | 11301 | 22907 | 0.868 |
| 4 | 22 | 35695 | 70780 | 2.682 |
| 16 | 22 | 132702 | 260308 | 9.789 |

The 19-qubit algorithm can use more active physical qubits after routing
and synthesis. These costs are a practical limitation. They do not
establish reliable hardware learning by changing only a backend name.

K=0 and K=4 target-compiled circuits also ran ideally for 32 shots each.
Both had full trajectory agreement. Their small samples test portability.
Compiled QPY hashes and calibration properties hashes are archived.

## Noise assessment and limits

The full backend-derived calibration-noise baseline was stopped without
results during a bounded attempt. The longer condition was not run. This
provides no evidence for or against noisy-task performance.

The completed sensitivity used 64 shots, seed 1729, reset failure 0.001,
readout error 0.01, and zero gate depolarization. Optional table exposure
uses T1=200 microseconds and T2=150 microseconds. Both exposure settings
use optimization level zero. This is not full calibrated hardware noise.

| Episodes | Exposure (us/step) | Measured mean | Nominal mean | Trajectory agreement |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1.2969 | 1.2344 | 0.906 |
| 4 | 0 | 1.6875 | 1.5781 | 0.875 |
| 16 | 0 | 2.4531 | 2.5000 | 0.891 |
| 16 | 1 | 2.6719 | 2.6406 | 0.922 |

Nominal-action return is recomputed from logged actions under the ideal
task. Measured reward can be corrupted. All shots remain in the report.
These small samples cannot resolve the extra memory exposure effect.
The apparent ordering of the two K=16 means must not be interpreted as
improved learning from additional relaxation.

## Checks and reproduction

- `uv sync --offline --quiet`: passed after the initial online sync.
- `uv run --no-sync pytest -q --ignore=tests/test_integration.py`: 99 passed.
- Seven final integration cases passed across the documented worker runs.
  Joint distributions use a predeclared 99% Weissman TV bound.
- `uv run --no-sync ruff check .`: passed.
- Clean notebook execution and HTML export are recorded in the checklist.
- Equation and figure PNGs were inspected. HTML preview was blocked
  by the local-file URL policy; no workaround was attempted.

Use `scripts/run_validation.py --shots 512 --max-episodes 16 --skip-noise`
for the ideal suite. The original combined run completed that stage; its
heavy native-noise stage was interrupted. Run the separate
`scripts/run_noise_assessment.py --shots 64 --timeout 150 --skip-full`
for the completed component-noise protocol. See README for target pilots.

## Outstanding evidence

Full calibration-noise robustness, scheduled idle noise, matched-duration
noisy controls, current hardware calibration, real QPU execution, and
CPU/GPU performance comparison remain unvalidated. The live adapter
was exercised only through a local backend substitute. The current result
is a validated ideal simulator demonstration with hardware cost limits.
