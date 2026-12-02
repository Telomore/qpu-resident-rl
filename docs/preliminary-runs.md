# Preliminary runs and superseded outputs

The development run first used a two-scratch-qubit lookup implementation. That
implementation was replaced by the four-scratch comparator implementation.
Its pilot outputs are not part of the final evidence.

The original combined runner completed all eleven ideal conditions. Before it
was stopped, it also printed three native-CX synthetic-noise pilot means:

| Episodes | Memory exposure per scheduled step (us) | Printed mean return |
| ---: | ---: | ---: |
| 0 | 0 | 1.0938 |
| 0 | 1 | 1.2344 |
| 4 | 0 | 1.7656 |

These are rounded console observations from 64 shots. The full grid did not
finish. Those pilots also used different compilation settings across exposure
conditions. Their raw counts were not retained in the reviewed summary when
the archived report replaced the working report. The final evidence does not
use these pilot means for a noise or learning conclusion.

The completed primary sensitivity reran the reset/readout/memory conditions
with consistent optimization level zero. It archived its full counts and
settings separately under `results/noise-final/`, with a reviewed copy in
`docs/validation-summary.json`. That model sets gate depolarization to zero.

The separate FakeTorino full-calibration-noise pilot produced no result before
it was stopped. Its zero-episode status and skipped four-episode status are
included in the reviewed summary. No hardware conclusion follows from the
stopped simulator call.
