# Many-qubit system and model scaling

Date: 2026-11-04. Version: 0.3.0. All outcomes are ideal simulations.

This is the historical Torino scaling assessment. The subsequent 156-qubit
FakeKingston runs are in the [largest-target report](advocate-target.md).
The original outcomes, timeout, and snapshot profiles remain separate.

## What grows

The system has N physical-state qubits and N-1 learned edge controllers.
The confidence model stores two bits per edge and uses 3N+1 total qubits.
The compact fail-switch model stores one bit per edge and uses 2N total.
These are persistent learned memory bits, not padding or inactive ancillas.
The reward comes from a physical Bell-state probe. Training keeps policy
and environment on qubits. The host constructs a circuit and reads final
results. Each shot is a complete independent training and evaluation run.

## Task and scope

Each edge chooses between CX and CZ. The correct action-label mapping
alternates across edges and is hidden from the learning rule. Bell probes
succeed with probability 1 for CX and 1/4 for CZ. The controller updates
only from that quantum reward flag. It never receives the mapping.

After local training, the policy assembles a chain GHZ state. Inverse GHZ
preparation followed by an all-zero measurement samples exact global
target fidelity. This detects phase coherence, not only Z correlations.
Verification consumes the prepared state. This task calibrates local
controls; it does not learn an arbitrary global quantum program.

## Completed runs and time limits

The main sizes used 128 shots, seed 1729, and a 180-second per-condition
budget. The compact 64 case used 64 shots. The two-bit 64 case timed out
at 64 shots and completed a separately declared 16-shot retry. Both
attempts remain in the archived data. No outcomes were postselected.

| Series | N | Bits/edge | K | Shots | Status | Sample F | Exact F |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| learning | 8 | 2 | 0 | 128 | completed | 0.2656 | 0.2500 |
| learning | 8 | 2 | 1 | 128 | completed | 0.5078 | 0.4873 |
| learning | 8 | 2 | 2 | 128 | completed | 0.4922 | 0.4873 |
| learning | 8 | 2 | 4 | 128 | completed | 0.8750 | 0.8009 |
| learning | 8 | 2 | 8 | 128 | completed | 0.9688 | 0.9770 |
| learning | 8 | 2 | 16 | 128 | completed | 1.0000 | 0.9997 |
| scale | 16 | 2 | 8 | 128 | completed | 0.9531 | 0.9547 |
| scale | 32 | 2 | 8 | 128 | completed | 0.9219 | 0.9122 |
| scale | 64 | 2 | 8 | 64 | timeout | — | 0.8347 |
| frozen | 8 | 2 | 8 | 128 | completed | 0.2656 | 0.2500 |
| inverted_reward | 8 | 2 | 8 | 128 | completed | 0.2422 | 0.2500 |
| phase_control | 8 | 2 | 16 | 128 | completed | 0.0000 | 0.0001 |
| scale | 64 | 2 | 8 | 16 | completed | 0.6250 | 0.8347 |
| compact_scale | 64 | 1 | 8 | 64 | completed | 1.0000 | 0.9996 |
| compact_baseline | 64 | 1 | 0 | 64 | completed | 0.2344 | 0.2500 |
| target_ideal | 64 | 1 | 8 | 64 | completed | 1.0000 | 0.9996 |

F is dimensionless GHZ target fidelity. K is training probes per edge.
Exact expectations come from an independent rational Markov reference.
The 16-shot confidence-model pilot at N=64 is imprecise and lower than
its expectation. More samples are needed to assess that discrepancy.
It is not the primary compact-model evidence. Pointwise 95% intervals
do not guarantee coverage of every condition in a collection.

![Ideal scaling and sampled uncertainty](../assets/large_scaling.png)

The compact N=64 run passed all 64 target projections. Its 95% Wilson
interval is 0.9434–1.0000; this does not establish perfect fidelity.
Its frozen initial policy passed 15/64 projections (0.2344), consistent
with the ideal baseline 0.25. Reward-inversion and phase controls are
reported separately. A phase-flipped all-correct state has fidelity zero.
A separate target_ideal row, when present, executes the IBM-transpiled
circuit in Aer. It tests ideal portability and still uses no hardware.

## IBM snapshot assessment

Profiles use FakeTorino's bundled 2025-02-26 calibration. They require no
account or live QPU. Every completed profile passed instruction checks.
Times below are instruction-duration lower bounds; they omit controller
overhead and are not measured hardware times. Routing adds qubits.

| N | Bits/edge | Circuit width | Target status | Active | CZ | Min ms |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 8 | 2 | 25 | compiled | 31 | 5903 | 0.626 |
| 16 | 2 | 49 | compiled | 49 | 26853 | 2.473 |
| 32 | 2 | 97 | compiled | 107 | 54909 | 5.047 |
| 64 | 2 | 193 | capacity_exceeded | — | — | — |
| 64 | 1 | 128 | compiled | 130 | 29325 | 4.496 |

The compact 64-system case fits and compiles, but 29,325 CZ gates and
a 4.496 ms lower bound remain serious practical costs. No full noise or
hardware learning conclusion follows from instruction compatibility.

## Validation and reproduction

Component tests exhaust the finite policy updates and physical reward
probabilities. Independent small-system statevector checks cover every
action pattern through five qubits. Integration compares sampled policy
marginals and global fidelity with the exact reference. Phase-flip and
incoherent-mixture controls also run on a full 64-system-qubit register.
The original seven slow tabular integration cases were not rerun because
their implementation was unchanged. Other original regression tests ran.

The notebook reads this reviewed evidence, recomputes expectations, and
executes a fresh small circuit from a clean kernel. See TODO for actual
test counts, notebook execution, and figure inspection status.

Reproduction commands and limits are in README. `run_large_scaling.py`
supports bounded retries with `--resume`; `large_cli` runs the compact
64-qubit case with `--policy-bits 1`. `profile_large_targets.py` assesses
the snapshot and has an append option for the compact 64 target profile.

## Outstanding work

Full noise, schedule-dependent memory relaxation, live calibration,
large-scale hardware execution (`N>=8`), and GPU speed comparison remain
unvalidated. (A separate small-scale `N=2–3`, `policy_bits=1` benchmark
comparing JAX CPU, Aer, and live `ibm_fez` was added later in
[benchmark/README.md](../benchmark/README.md).) MPS efficiency depends on
low-entanglement structure. The controller family is a finite policy rather than
unrestricted many-body RL. The sparse N=64 confidence-model estimate needs more
statistical work.

## Sources

- [Aer MPS method](https://qiskit.github.io/qiskit-aer/tutorials/7_matrix_product_state_method.html)
- [IBM local testing](https://quantum.cloud.ibm.com/docs/en/guides/local-testing-mode)
- The exact task and gates are specified in `large-system-contract.md`.
