# Largest IBM target: resident environment and model

Review date: 2026-11-05. Project version: 0.4.0.
All sampled outcomes below are ideal simulator results.

## Target assumption and access

IBM's public fleet lists 156 programmable qubits on Heron systems.
The platform's separate physical-qubit figure is not a circuit budget.
The Qiskit Advocate FAQ describes tier-dependent compute access.
It does not establish the user's entitlement to a specific processor.
No account was queried and no real QPU job was submitted.

Sources checked on 2026-11-05: [IBM public compute fleet](https://quantum.cloud.ibm.com/computers?system=&type=Heron) and
[IBM Qiskit Advocate FAQ](https://www.ibm.com/downloads/documents/us-en/12f5a71116cdc15e).

This study uses `FakeKingston` from the locked Runtime SDK.
Its bundled calibration date is `2026-04-15T09:15:15+02:00`.
It is an offline snapshot. It is not a live calibration or access check.
The `largest` alias selects the widest member of the curated installed
snapshot set. Ties select Kingston in a stable order. It does not discover
future IBM systems. Named aliases include `kingston`, `boston`, `aachen`,
`fez`, `torino`, and `nighthawk`. Account access remains unverified.

## Use case and width budget

Each controller calibrates one neighboring entangler with Bell probes.
Reward is a flag computed from the quantum probe state. Gates consume
that flag and update persistent policy memory. Python does not read
rewards, select actions, or change learned memory during a shot.
The learned edge policies then assemble a GHZ state across the system.
Inverse GHZ preparation measures exact global target fidelity, including
phase coherence. This terminal verification consumes the prepared state.

| Controller | System | Learned memory | Shared work/reward | Total |
| --- | ---: | ---: | ---: | ---: |
| Compact one-bit fail-switch | 78 | 77 | 1 | 156 |
| Two-bit confidence | 51 | 100 | 3 | 154 |

The total widths are 2N and 3N+1, where N is the system-qubit count.
The two-bit model has 2 unused qubits.
Neither model can add a system qubit within this 156-qubit budget.
These are
finite-state local controllers, not neural networks or a global RL model.

## Completed native-circuit ideal simulations

Shot counts used: [64]; simulator/transpiler seed: 1729.
Each shot is an independent full training/evaluation run.
K is the number of probes per edge.
K=0 freezes the initial policy and gives the untrained baseline.
K=8 enables learning. Completed conditions: 4 of 4.
Declared condition deadlines in seconds: [180].
No outcomes were selected after sampling.

| Controller | N | K | Passes/shots | Sample fidelity | 95% Wilson | Exact |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| Compact | 78 | 0 | 21/64 | 0.328125 | 0.2257–0.4500 | 0.250000 |
| Compact | 78 | 8 | 64/64 | 1.000000 | 0.9434–1.0000 | 0.999554 |
| Confidence | 51 | 0 | 14/64 | 0.218750 | 0.1350–0.3343 | 0.250000 |
| Confidence | 51 | 8 | 55/64 | 0.859375 | 0.7538–0.9242 | 0.867409 |

Fidelity is dimensionless. The exact values use an independent rational
Markov reference. The sampled values have finite-shot uncertainty.
The intervals are pointwise. Passing 64/64 checks does not establish
perfect fidelity. The baselines have different circuit durations and
are suitable ideal initial-policy comparisons, not matched noisy
causal controls. The two learned modes also use different model rules.

Each circuit was transpiled to the snapshot's native instructions
before ideal MPS simulation. MPS uses no forced bond-dimension cap.
The default numerical truncation threshold is 1e-16. The task has
structured low entanglement. This is not arbitrary many-body scaling.

| Controller | K | Active physical | CZ gates | Depth | Min ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 0 | 155 | 2,819 | 7,397 | 0.252 |
| Compact | 8 | 156 | 36,952 | 95,456 | 5.949 |
| Confidence | 0 | 151 | 1,784 | 4,783 | 0.164 |
| Confidence | 8 | 154 | 89,625 | 152,570 | 8.601 |

The selected target has 156 programmable qubits. The resource
reports retain the compiled physical register width in each case.
Active width counts qubits touched by compiled operations. The frozen
circuits can leave reward/update work inactive. They still measure all
system and learned memory outputs. Times are instruction-duration
lower bounds. They exclude controller latency and server additions.
They are not measured QPU times or performance comparisons.

The trained native circuits have tens of thousands of CZ gates.
No full-noise or live-hardware result supports reliable learning at
these depths. Target compatibility and ideal correctness are separate
from useful execution on today's noisy processors.

## Reproduction and later hardware transition

Use the locked Python 3.12 environment from the repository root:

```bash
uv sync --locked
uv run python scripts/run_advocate_target.py --shots 64 --timeout 180
uv run python scripts/archive_advocate_results.py
uv run python scripts/create_large_notebook.py
uv run python scripts/execute_notebook.py notebooks/02_many_qubit_control.ipynb
```

Add `--resume` to reuse completed conditions with matching snapshot
and SDK versions. Failures and timeouts remain visible in raw reports.
For a single fit:

```bash
uv run python -m qpu_rl.large_cli --fit-target --target-name largest \
  --policy-bits 1 --episodes 8 --shots 64 --target-ideal
```

Use `--policy-bits 2` for the confidence model.
The CLI defaults to the largest curated target. Shared legacy helper
APIs still default to Torino. Use `--target-name torino` to reproduce
the archived v0.3 native run explicitly.

A later real run uses the same circuit builder and shared execution
adapter. Select a verified live backend with `--backend-name` and
provide an explicit system size after checking that backend. The
`--fit-target` and `--target-ideal` options refer to offline snapshots
and cannot be combined with live execution. Current calibration,
instruction limits, plan access, and noise must be assessed first.
No real run was requested or performed here.

## Evidence provenance and limits

The machine-readable [reviewed summary](advocate-summary.json) retains
all four raw results, counts, circuit hashes, settings, package
versions, snapshot property hashes, and consistency checks. Its source
hashes describe archive time, not an unrecorded execution-time hash.
Raw reports remain unchanged under ignored `results/advocate_target/`.
The previous [Torino scaling report](large-systems.md) and its timed-out
confidence stress case remain separate. No external dataset is used.

This demonstrates a resident finite-state learning workflow in ideal
Qiskit simulation and offline IBM-target compilation. It does not
establish arbitrary large-model training, a speed advantage over
CPU/GPU systems, noise robustness, or account entitlement.
