# Frozen implementation contract

## Task

The task is a synthetic deterministic episodic MDP. State bit `s=0` is the start
state. State bit `s=1` is the second decision state. Done bit `d=1` is terminal.
Actions are binary. `quit_action` and `good_action` are each zero or one.

| State | Action | Next state | Next done | Reward |
| --- | --- | --- | --- | --- |
| 0, active | quit_action | 0 | 1 | 1 |
| 0, active | other | 1 | 0 | 0 |
| 1, active | good_action | 1 | 1 | 3 |
| 1, active | other | 1 | 1 | 0 |
| either, done | either | unchanged | 1 | 0 |

All episodes start at `(s,d)=(0,0)` and contain two scheduled steps. Terminal
masking makes the second step inert when the first step terminates. Test all four
action-label assignments. Reward units are dimensionless task points.

## Learner

The Q table contains four unsigned two-bit entries. Entry `2*s+a` estimates the
return for state `s` and action `a`. Within an entry, bit zero is least significant.
The full register is ordered entry zero bits, entry one bits, and so on.
Initialize all entries to zero. On an active transition use reward as the target
if next_done is one, otherwise use `max(Q(next_state,0), Q(next_state,1))`.
Replace only `Q(s,a)`. This is Q-learning with alpha=gamma=1 for this deterministic
acyclic task. Mask the update if old_done is one. No fractional arithmetic is used.

Training uses epsilon=1/2: with probability 1/2 select a uniform action, otherwise
select a highest-valued action. Break ties uniformly. Evaluation uses epsilon=0
with uniform ties. A disabled-learning control keeps Q fixed at zero.

## Interfaces and ownership

- `environment.py` is owned by the environment worker. Export immutable
  `TaskSpec(quit_action=0, good_action=1)` with input validation, pure
  `transition(state, done, action, task) -> (next_state, next_done, reward)`, and
  `append_transition(circuit, state, done, action, next_state, next_done,
  reward, task) -> None`. `reward` is a two-qubit sequence, least significant
  first. Output registers start at zero. Preserve all inputs. Implement with
  ordinary gates, no classical conditionals.
- `reference.py` and `tests/test_reference.py` are owned by the reference worker.
  The reference must implement the specification independently of circuit code.
  Export exact evaluation and training-distribution functions with documented
  names, and a serializable evidence summary. It must support all four tasks,
  configurable episode counts, and frozen learning. It may import TaskSpec for
  configuration but must not call environment.transition for its calculation.
- `learner.py`, `tests/test_learner.py`, and `docs/learner.md` are owned by the
  learner worker. Export `LearnerWorkspace` (or document its constructor),
  `append_policy(...)` and `append_update(...)` using the register semantics
  above. Arrange a concrete callable interface with the coordinator promptly.
  Policy/update inputs are preserved except action output and the selected Q
  value. Policy action starts at zero. Mask policy output to zero if old_done=1.
  Workspace may be unconditionally reset, but never reset Q or live inputs.
- The coordinator owns composition, execution, CLI, backend profiling, notebook,
  dependencies, documentation, checklist, and Git. Workers must not edit these.

## Physical semantics and validation

Q values are computational-basis data. Quantum gates implement the classical
learning rule; no algorithmic quantum advantage is assumed. Random policy coins
must be dephased/discarded correctly so the transition kernel matches the reference.
An overwritten old value may be discarded through reset; do not claim the whole
training process is unitary. Provide a register cleanup contract.

Python may unroll episodes while constructing a circuit. It may not inspect job
results or update the learner between steps. Each shot trains a new learner. The
final evaluation is inside the same circuit and has learning disabled. Passive
evaluation measurements may log the trajectory before workspace reuse; all
results are consumed only after execution. No measurement controls policy logic.

Test ideal numerical behavior independently before noisy execution. Record gate,
reset, depth, width, and target details. Distinguish ideal correctness, target
compatibility, simulated noise robustness, and untested hardware performance.
