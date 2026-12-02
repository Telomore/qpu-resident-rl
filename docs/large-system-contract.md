# Many-qubit extension contract

## Objective and limits

Scale the actual quantum environment and learned controller memory together.
The simulator task calibrates each nearest-neighbor entangler using local Bell
probes, then assembles and verifies an N-qubit GHZ state with the learned policy.
This is local training followed by global assembly, not unrestricted many-body
reinforcement learning or a learned neural network. Preserve the v0.2 interfaces.
The host does not read rewards or update policy between training steps.

## Environment and action bank

System qubits are `system[0:N]`. There are N-1 edge contexts. Context i uses
qubits i and i+1. Each edge has a fixed `good_action` in {0,1}. By default it is
`(i+1)%2`, so the mapping alternates and the initial policy is incorrect on
half the contexts. The agent receives no direct mapping input.

An action matching the edge's good_action applies CX(left,right). The other
action applies CZ(left,right). Both are physically implemented gate choices.
The action is the high bit of that edge's two-bit policy memory.

For a training probe, reset the pair, apply H(left), then the selected entangler.
The target is Bell Phi+. Decode it by CX(left,right), H(left), then compute a
reward flag for both decoded system bits being zero. This two-qubit check has
success probability 1 for the correct action and 1/4 for the wrong action.
Its reward comes from the quantum state, not from comparing action labels.
Consume reward in the gate-based learner and reset the pair and reward. Other
system bits and all other policy contexts remain unchanged.

Reward is not measured or consumed by Python during training. It can be
entangled with the probe; workspace reset implements the required discard.

## Factorized policy model

Each edge owns a two-bit saturating confidence state c in {0,1,2,3}. Bit zero is
least significant. Values 0,1 select action 0; values 2,3 select action 1.
Initialize each context to c=1 (weak action zero). There is no extra exploration
coin; quantum probe rewards provide stochastic observations.

On reward success, strengthen the current preference. On failure, move toward
the alternative. The exact transition table is:

| Old c | reward=0 | reward=1 |
| ---: | ---: | ---: |
| 0 | 1 | 0 |
| 1 | 2 | 0 |
| 2 | 1 | 3 |
| 3 | 2 | 3 |

Compute the replacement into two clean scratch bits, swap into this context,
then reset scratch to discard old memory. No other policy cell changes. A
disabled-learning control leaves every cell at its initial value. Optional
reward inversion is an explicitly labeled negative control.

This is a finite-state reward-driven policy, not the original Q-learning rule.
Memory is 2*(N-1) qubits. Two update scratch bits and one reward flag are shared.
Total circuit width is 3*N+1. No exponential table or dense unitary is used.

An optional compact controller uses one bit per edge, initially zero. Success
keeps the current action. Failure toggles it. This needs no update workspace and
has total width 2*N: N system, N-1 memory, one reward. For a noiseless correct
action, success is certain. An initially incorrect action remains incorrect after
K probes with probability (1/4)^K. Reward inversion and frozen controls are
supported. This is a distinct fail-switch policy, not a two-bit confidence model.
It is not guaranteed to retain a correct action under noisy failed probes.

## Global evaluation

After all training probes, reset only the system. Apply H(system[0]) and then
the learned selected entangler along each edge in order. This prepares the
candidate state. Learning is disabled during evaluation.

For exact target-fidelity sampling, append inverse GHZ preparation: CX along
the chain in reverse order, then H(system[0]). Measure all system bits. The
probability that ALL decoded system bits are zero equals global GHZ fidelity.
This terminal check needs no N-controlled reward gate. Post-processing after
the complete shot is allowed and never feeds training.

One classical register `out` contains N decoded system bits first, then all
2*(N-1) memory bits. Measure memory only at the end. Each shot is an independent
full training and evaluation run. The prepared state is consumed by verification.

With this particular action bank, any incorrect edge blocks GHZ growth and gives
global fidelity 1/4; all-correct edges give fidelity 1. This must be verified with
independent small-system statevectors, not assumed for arbitrary actions.

## Exact reference and validation

Independently propagate the four-state confidence Markov chain using probe
success probabilities (1 or 1/4). Context probes and memory are independent in
the ideal model. The global ideal expectation is 1/4 + 3/4 times the probability
that every context chooses its correct action. Test normalization, frozen
learning, and inverted rewards. This factorization does not hold for arbitrary
correlated hardware noise.

Verify the physical Bell reward with both action mappings. Verify global GHZ
fidelity for all small-system action patterns. Negative controls include a phase
flip on GHZ (fidelity zero) and an incoherent all-zero/all-one mixture (fidelity
1/2). Computational-basis correlations alone cannot establish GHZ coherence.

Use MPS simulation without a forced bond-dimension cap. Compare small circuits
with dense statevector or density-matrix calculations. Test 8,16,32 system
qubits, and attempt 64 with a bounded shot/time budget. MPS efficiency here is
due to structured low entanglement; qubit count is not a quantum advantage claim.

Compile 8/16/32 system-qubit circuits to the bundled IBM target when capacity
allows. Report total width, active physical qubits, native gate counts, duration,
and snapshot date. The 64-system-qubit case needs 193 circuit qubits and cannot
fit the existing 133-qubit FakeTorino target. The compact version needs 128 and
can be submitted to target compilation. Detect and report these separately.

## Largest-target extension

The v0.4 CLI selects a named offline snapshot with `--target-name`. The `largest`
alias selects the widest curated installed snapshot, with stable Kingston-first
ties. It is not live fleet or account discovery. Legacy helper APIs still
default to Torino. A selected snapshot's date and capacity must be recorded.

For the verified public maximum of 156 programmable qubits, the compact model
fits N=78: 78 system + 77 learned memory + one reward. The confidence model fits
N=51: 51 system + 100 learned memory + three shared work qubits = 154. The next
size of each model exceeds capacity. `--fit-target` calculates these budgets.
The resource report must distinguish logical width, compiled register width,
and active physical qubits. Compilation may route through available spare qubits.

Fit both models, compile to native instructions, and run bounded ideal simulation
for trained K=8 and untrained K=0 policies. Archive all attempts and compare with
the independent exact reference. Keep historical Torino evidence unchanged.
Do not infer real hardware robustness, speed advantage, or Advocate access from
these runs. The public fleet capacity and Advocate program terms are separate
facts. No personal entitlement was verified and no hardware job was submitted.

The offline snapshot options cannot be combined with live execution. A future
authorized live run uses the shared circuit builder and execution adapter with
an explicit system size and a verified backend. Current access, instruction
support, calibration, and practical depth/noise limits must be assessed then.

## Ownership

- `quantum_environment.py`, `tests/test_quantum_environment.py`: environment worker.
- `confidence_policy.py`, `tests/test_confidence_policy.py`: policy worker.
- `large_reference.py`, `tests/test_large_reference.py`: independent reference worker.
- Composition, execution, scaling reports, CLI, notebook, project docs, and Git:
  coordinator. Workers do not edit dependencies, version, checklist, or commits.
