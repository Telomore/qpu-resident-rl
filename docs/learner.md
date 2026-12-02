# Gate-based learner

The learner stores four unsigned two-bit Q values in eight qubits. Entry
`2 * state + action` uses two qubits. The lower index in each pair stores the
least-significant bit. Thus the register order is
`Q(0,0)[0], Q(0,0)[1], Q(0,1)[0], Q(0,1)[1], Q(1,0)[0], ...`.

For an active transition, the update is

\[
Q(s,a) \leftarrow
\begin{cases}
r, & d'=1,\\
\max\{Q(s',0), Q(s',1)\}, & d'=0 \text{ and bootstrapping is enabled},\\
0, & d'=0 \text{ and bootstrapping is disabled}.
\end{cases}
\]

Here `s` and `a` are the state and action before the transition. `s'` and
`d'` are the next state and next terminal flag. `r` is a two-bit task reward.
All values are unsigned integers from zero to three. The update uses
\(\alpha=\gamma=1\). The old terminal flag masks the update: if `done=1`, the
Q table is unchanged. These choices match the frozen deterministic task; they
do not define a general-purpose arbitrary-precision learner.

## API and allocation

Allocate eight Q qubits, one qubit for each scalar input or output, two reward
qubits, and a four-qubit scratch register:

```python
from qiskit import QuantumCircuit, QuantumRegister
from qpu_rl.learner import LearnerWorkspace, append_policy, append_update

q_values = QuantumRegister(8, "q")
state = QuantumRegister(1, "state")
done = QuantumRegister(1, "done")
action = QuantumRegister(1, "action")
next_state = QuantumRegister(1, "next_state")
next_done = QuantumRegister(1, "next_done")
reward = QuantumRegister(2, "reward")  # little-endian: [LSB, MSB]
work = QuantumRegister(4, "learner_work")
circuit = QuantumCircuit(
    q_values, state, done, action, next_state, next_done, reward, work
)
workspace = LearnerWorkspace.from_register(work)

append_policy(circuit, q_values, state[0], done[0], action[0], workspace, epsilon=0.5)
append_update(
    circuit,
    q_values,
    state[0],
    done[0],
    action[0],
    next_state[0],
    next_done[0],
    reward,
    workspace,
)
```

The qubit arguments for `state`, `done`, `action`, `next_state`, and
`next_done` are individual Qiskit qubits. `q_values` and `reward` are ordered
sequences. All live qubits must be distinct. Initialize the Q table and
classical data registers in computational-basis states. Initialize `action`
to `|0>` before each policy call. A caller can reset `action` after it has
been consumed and before the next call.

`append_policy(..., epsilon=0.5)` implements training. Its two Hadamard coins
give a 50% uniform exploration choice and uniform tie breaking for the greedy
choice. `epsilon=0.0` implements evaluation with uniform tie breaking. Other
epsilon values are rejected. If `done=1`, the policy leaves the zero action
output unchanged.

`append_update(..., learning_enabled=False)` leaves the Q table fixed and
clears the workspace. Set `bootstrap_enabled=False` for an ablation that
assigns zero to nonterminal targets. Terminal transitions still use reward.

## Gate and cleanup contract

The implementation uses a reversible two-bit comparator and controlled
selection to read the maximum. It does not build a dense unitary. Workspace
qubits zero and one hold the new two-bit target. Workspace qubit two holds the
greater-than flag, and qubit three temporarily holds high-bit equality. The
comparator scratch is uncomputed before selection ends. The routine swaps the
target into the one selected Q entry when `done=0`, then resets workspace. The
reset discards the overwritten old Q value. This is a basis-data update with
an explicit discard; it is not a unitary operation on the full learner state.

Policy selection resets all four workspace qubits before use and after use.
The first two qubits are random coins. The other two hold comparison scratch.
The random coins can be correlated with the action before cleanup. Reset
discards those coins and leaves the action with the required classical
probability distribution. Update also resets workspace on entry and after
overwrite. The Q table and live inputs are never reset. A disabled update
only resets workspace. The caller owns reset of the action output before
reusing it.

Each operation needs exactly four dedicated workspace qubits and no other
algorithmic ancilla. Policy selection adds one Hadamard in evaluation and two
in training. Both policy and update use a short reversible comparator instead
of enumerating every Q-value pair. An enabled update also has two
terminal-reward Toffolis and eight controlled-X operations for the conditional
swaps. Transpiled gate counts depend on the target basis and connectivity.
These statements describe the constructed circuit, not hardware cost or
performance.

Q values and all policy/update inputs are computational-basis data. There is
no host-side lookup, measurement, reward feedback, or parameter update between
scheduled steps. Python unrolls the fixed gate network when it builds the
circuit. Each shot starts with its own learner state.
