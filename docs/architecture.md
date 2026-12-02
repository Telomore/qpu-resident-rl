# Architecture and research limits

## Objective

The [plain-language guide](plain-language-guide.md) explains the current project
and compares its structure with a classical GPU system that keeps data in VRAM.
The [nomenclature and glossary](nomenclature-and-glossary.md) defines symbols,
units, abbreviations, and the terms used across the three experiments.

See the [visual walkthrough and Mermaid overview](workflow.md) for the many-qubit
training loop and its host/device boundary.

Execute a bounded reinforcement learning agent and its environment inside one
quantum circuit. Each shot contains initialization, training, and a separate
evaluation. The host constructs the circuit before submission. It consumes
results after execution. It never selects actions or changes Q values during
training.

This is an engineering validation task. Quantum gates implement a classical
tabular learning rule on computational-basis registers. The project does not
claim a quantum learning advantage or a practical replacement for JAX in VRAM.

## Device registers

This section describes the original tabular task. The many-qubit extension uses
the separate register budget described below.

The Q table has four entries. Each entry is an unsigned two-bit value. Entry
`2*s+a` refers to state `s` and action `a`. All bits are little endian.
The environment has current state, current done, next state, and next done bits.
The action uses one bit. The reward uses two bits. The learner declares its own
workspace size. The composition allocates workspace from that declaration.

The state and done bits distinguish the start state, second decision state, and
terminal status. Terminal steps leave state unchanged and return zero reward.
Two steps are scheduled for each episode. The second step is inert if the first
step terminates.

The learner uses epsilon=1/2 during training. Exploration and ties are uniform.
Evaluation uses epsilon=0. Learning is disabled during evaluation.
Alpha and gamma are both one. Terminal targets are observed rewards. The only
nonterminal reward is zero, so nonterminal targets are maximum successor values.
These choices are specific to the deterministic, acyclic validation task.

## Data flow and cleanup

Each step prepares an action from the current state and Q table. The transition
circuit computes next state, next done, and reward into zero outputs. The learning
circuit consumes this transition and overwrites the selected table entry.
The composition then discards the old state, transfers the next state, and
clears action and reward workspace. Episode reset preserves the Q table.

Resets discard information. The complete process is a quantum channel, not a
unitary algorithm. The learner dephases random choices by discarding their coins.
Its resulting classical transition probabilities must match the independent
reference. Passive evaluation measurements are logged before workspace reuse.
They never control later operations.

## Execution paths

The normal simulator path uses the client-side Runtime Sampler with an Aer
matrix-product-state backend. All training gates are part of the submitted
circuit. No loop over returned rewards exists. Python loops only build circuits.

The target assessment compiles to a bundled IBM FakeTorino calibration snapshot.
This requires no account and no quantum hardware allocation. Target compilation
checks every resulting instruction and qubit tuple. Target simulation uses this
same compiled representation when supported. A later real-hardware adapter can
use the same circuit builder and Sampler interface with a live backend. Live
calibration, compatibility, access, and resource checks remain necessary.

## Many-qubit environment and model

The many-qubit path preserves the execution boundary above. Its environment is
an N-qubit quantum system. Its learned model is a collection of local edge
controllers. Each edge uses a Bell probe to generate reward. Gates update that
edge's persistent one- or two-bit memory, then reset the probe workspace.
After training, the learned actions assemble an N-qubit GHZ candidate. A terminal
inverse-target measurement samples fidelity and consumes the candidate state.
This is local calibration followed by global assembly. It does not train a
neural network or solve unrestricted many-body control.

The `large_cli` path selects an offline target with `--target-name`. The `largest`
alias uses the widest curated installed snapshot. The current locked set selects
FakeKingston with 156 programmable qubits. Legacy execution helper APIs retain
Torino defaults. Target metadata record the snapshot date, offline status, and
unverified account access. No credential or live service operation is required.

`--fit-target` includes the environment, learned model, and shared workspace.
It fits 78 system qubits plus 77 compact policy bits and one reward bit, or 51
system qubits plus 100 confidence bits and three work/reward bits. Native target
compilation and ideal simulation completed for both fits. Their native gate
counts and depths remain large. See the [largest-target report](advocate-target.md)
for the actual outcomes, intervals, and hardware limits. The [historical scaling
report](large-systems.md) preserves the prior Torino assessment separately.

For a later authorized hardware run, the builder stays the same. The shared
adapter compiles for a verified live backend. Provide an explicit system size;
offline `--fit-target` and `--target-ideal` cannot be combined with live execution.
Current access and practical depth/noise limits require separate assessment.

## Reproducibility

The separate [CartPole experiment](cartpole.md) keeps its environment, 96-qubit
Q table, reward, and updates in one 156-qubit circuit. Its restricted basis
simulator executes gate instructions and audited random coins. It has no online
physics or learner callback. Independent Aer and numerical checks validate the
same circuit. Its coarse-grid limits and native/noise timeouts remain explicit.
Read [the CartPole contract](cartpole-contract.md) before changing that experiment.

The lockfile defines package versions. Experiment JSON files record seeds,
episode counts, label assignments, ablations, timing, and resources. The target
profile records snapshot identity and calibration provenance. Raw generated
outputs go under ignored `results/`. Small reviewed evidence is copied to docs.
There is no external dataset. Task constants are synthetic inputs, not empirical
observations.

## Feasibility levels

1. Exact reference calculations establish the intended learning behavior.
2. Ideal circuit simulation tests the implemented behavior.
3. IBM snapshot compilation establishes instruction compatibility with that
   snapshot. It does not establish success on a current physical processor.
4. Noise simulation tests only the declared model.
5. Real-hardware learning and useful performance require live physical
   measurements (demonstrated at small scale `N=2–3` on `ibm_fez` in
   [the benchmark report](../benchmark/README.md); larger experiments remain
   simulator-only).

Storage width alone is not a feasibility test. Two-qubit gates, resets, routing,
duration, and memory relaxation can make a small-register circuit ineffective.
Longer training can improve the ideal learner while worsening physical results.

## Noise interpretation

The configurable native-CX model is synthetic. It includes explicit gate,
reset, and readout errors. Optional identity channels expose the learned table to
a declared relaxation duration once per scheduled step. This is a sensitivity
scenario. It is not a complete scheduled idle-noise calculation.

The IBM snapshot-derived model approximates calibrated gate and measurement
errors. It can omit idle exposure, leakage, nonlocal crosstalk, drift, and other
hardware effects. Report those omissions. Report measured reward and reward
recomputed from the logged actions under the nominal task. Do not discard failed
or corrupted trajectories when reporting overall performance.

## References

- [IBM dynamic circuits](https://quantum.cloud.ibm.com/docs/en/guides/execute-dynamic-circuits)
- [IBM local testing](https://quantum.cloud.ibm.com/docs/en/guides/local-testing-mode)
- [IBM noise models](https://quantum.cloud.ibm.com/docs/en/guides/build-noise-models)
- [IBM qubit initialization](https://quantum.cloud.ibm.com/docs/en/guides/repetition-rate-execution)
- [IBM workload estimates](https://quantum.cloud.ibm.com/docs/en/guides/estimate-job-run-time)
- [Q-learning and original publications](https://cml.rhul.ac.uk/qlearning.html)

Documentation and package information were checked on 2026-11-04.
