# Exact classical reference

`qpu_rl.reference` is an independent finite-state reference for the two-step
task. It does not call `environment.transition` or use circuit code. It uses
exact rational probabilities for the epsilon-half training policy and the
uniform-tie greedy evaluation policy.

The Q table starts at `(0, 0, 0, 0)`. Its values follow the order
`2 * state + action`. One training episode takes one or two active actions.
The second scheduled step has no effect when the first action ends the episode.
The learner uses alpha=gamma=1. The optional bootstrap ablation removes only the
nonterminal next-state value from the first update. The frozen-learning control
does not change the zero table.

## Ideal training evidence

The table reports the exact-reference mean evaluation return and the probability
of receiving return 3 after training. The task has a maximum return of 3.
All four assignments of the quit and good action labels produce the same return
distribution. The horizon 32 gives more than 97% probability of return 3 in this
ideal model. This is a horizon recommendation for the synthetic task only. It
does not establish noisy-simulator or hardware performance.

| Training episodes | Mean evaluation return | Probability of return 3 |
| ---: | ---: | ---: |
| 0 | 1.2500 | 0.2500 |
| 1 | 1.3125 | 0.1875 |
| 2 | 1.3281 | 0.1719 |
| 4 | 1.5479 | 0.2744 |
| 8 | 2.0339 | 0.5170 |
| 16 | 2.6355 | 0.8178 |
| 32 | 2.9555 | 0.9778 |

At one episode, the mean rises while the probability of the maximum return falls.
The training policy is stochastic, and early visits can favor the quit action.
The exact evaluation distribution is therefore more informative than the mean
alone.

With learning disabled, the zero table remains fixed and the mean return stays
at 1.25 for every horizon. With bootstrapping disabled, learning does not pass
the second-state value back to the first state. The policy then learns to prefer
the quit action. At 16 episodes, the mean return is approximately 1.0000.

## Reproduce the summary

```python
from qpu_rl.reference import evidence_summary

summary = evidence_summary((0, 1, 2, 4, 8, 16, 32))
```

The summary contains exact fraction strings for every probability and mean. It
is JSON serializable. `train_and_evaluate` returns the joint final-Q and
evaluation-trajectory distribution. `return_distribution` aggregates that
result by final Q table and total reward.
