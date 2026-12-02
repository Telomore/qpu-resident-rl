# Implementation audit

## Device boundary

The composition builds the task and learner operations in one circuit. Each
simulator shot starts from a zeroed circuit state and runs its own training
sequence. The host collects results after the sampler finishes. The run metadata
records zero host training-feedback calls and one sampler submission.

The final policy uses epsilon zero. The circuit appends Q updates only to the
training steps. It measures the final Q table and evaluation trajectory. These
measurements do not control later circuit operations. The ideal integration test
checks all 18 output bits and rejects classical control-flow instructions.

The integration test compares the sampled joint distribution of final Q table
and evaluation return against the exact classical reference. It uses 1024 shots,
a fixed simulator seed, and a finite-sample total-variation bound based on the
exact support size. It covers all four action-label assignments and the frozen
learning and disabled-bootstrap controls.

## Interpretation limits

The exact reference and ideal simulator test establish agreement for this
synthetic task. They do not establish robustness to physical errors or hardware
feasibility. The configured noise channels are synthetic sensitivity settings.
The optional identity instruction applies the declared memory channel to the Q
register. It is not a schedule-aware model of all idle time.

IBM target compilation uses a bundled fake-backend snapshot. It checks
instruction compatibility with that snapshot. It does not submit a job or
measure live device performance.

## Validation status

- Exact reference tests: 19 passed.
- Learner tests: 49 passed, as reported by the learner worker.
- Ideal integration tests: all six joint-distribution cases passed. They cover
  K=0, K=2, and K=4 across all four action-label assignments, plus frozen and
  no-bootstrap controls. The separate memory-exposure structure test passed.
  The 1024-shot run also had exact trajectory agreement and one sampler
  submission per run. The fixed seeds passed the 99% per-case TV bound.
- Noisy simulation and IBM target compilation: coordinator validation.
- Real QPU execution: not authorized and not performed.
