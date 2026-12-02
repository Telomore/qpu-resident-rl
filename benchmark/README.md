# Apples-to-Apples Benchmark: JAX CPU vs. Laptop Aer vs. Real IBM QPU

Run date (UTC): `2026-12-02T13:42:56.998497+00:00`  
Workload: `LargeExperiment` (`policy_bits=1`, compact 1-bit fail-switch), `shots=1,024` independent learners per condition, fixed seed `1729`.

![Apples-to-apples benchmark comparison](benchmark_comparison.png)

## 1. Evidence Categories & Apples-to-Apples Scope

This benchmark keeps four evidence categories strictly separate:

1. **Exact rational reference** (`qpu_rl.large_reference`): closed-form analytical expectation.
2. **Classical JAX CPU** (`benchmark/jax_runner.py`): `jax.jit` + `jax.vmap` on Apple M3 CPU executing the exact stochastic Bell-probe reward law (`P(r=1 | CX)=1`, `P(r=1 | CZ)=1/4`) and GHZ projector law (`P=1` if all edges correct, else `1/4`) across all 1,024 learners in parallel. It does **not** simulate Hilbert-space amplitudes.
3. **Qiskit Aer CPU** (`benchmark/aer_runner.py`): full quantum gate-circuit simulation on Apple M3 CPU in two modes — **Aer Ideal** (noiseless) and **Aer Noisy (`FakeFez`)** (offline calibrated noise snapshot, `optimization_level=3`).
4. **Real IBM Quantum Hardware (`ibm_fez`)** (`benchmark/ibm_runner.py`, verified via IBM Quantum MCP): `SamplerV2` with `shots=1024`, `dynamical_decoupling=True` (`XY4`, `skip_reset_qubits=True`), `twirling.enable_gates=True`, and `twirling.enable_measure=True`. Note: IBM MCP's `run_sampler_tool` returned an upstream `SamplerOptions` type mismatch error, so jobs were submitted via the locked `qiskit-ibm-runtime` 0.51.0 client against the same active account and cross-verified through IBM MCP job and usage tools.

Each shot executes one complete independent training-and-evaluation run with zero host reward feedback during training.

## 2. Learning Quality: Observed GHZ Fidelity & Policy Accuracy

| Condition | Exact F | JAX CPU F (pol%) | Aer Ideal F (pol%) | Aer Noisy FakeFez F (pol%) | Real ibm_fez F (pol%) | ibm_fez 95% Wilson CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| N=2, K=0 (baseline) | 0.2500 | 0.2539 (0.0%) | 0.2705 (0.0%) | 0.2549 (2.4%) | **0.2656** (4.8%) | [0.2395, 0.2935] |
| N=2, K=1 | 0.8125 | 0.8125 (75.8%) | 0.8154 (75.4%) | 0.7520 (72.0%) | **0.6719** (65.2%) | [0.6425, 0.6999] |
| N=2, K=2 | 0.9531 | 0.9561 (94.3%) | 0.9639 (94.8%) | 0.8594 (86.3%) | **0.7070** (70.2%) | [0.6784, 0.7341] |
| N=2, K=4 | 0.9971 | 0.9961 (99.6%) | 0.9980 (99.8%) | 0.8955 (88.4%) | **0.6377** (66.5%) | [0.6078, 0.6666] |
| N=2, K=4 (frozen control) | 0.2500 | 0.2539 (0.0%) | 0.2578 (0.0%) | 0.2891 (6.6%) | **0.3408** (17.6%) | [0.3124, 0.3704] |
| N=3, K=0 (baseline) | 0.2500 | 0.2539 (50.0%) | 0.2461 (50.0%) | 0.2422 (50.0%) | **0.2188** (49.1%) | [0.1945, 0.2451] |
| N=3, K=2 | 0.9531 | 0.9443 (96.6%) | 0.9580 (97.0%) | 0.7207 (86.6%) | **0.3545** (57.5%) | [0.3258, 0.3843] |

### Causal Learning Gains (Trained minus Control / Baseline)

| Contrast | Exact | JAX CPU | Aer Ideal | Aer Noisy FakeFez | Real ibm_fez |
| --- | ---: | ---: | ---: | ---: | ---: |
| N=2: K=2 peak − K=0 baseline | +0.7031 | +0.7021 | +0.6934 | +0.6045 | **+0.4414** |
| N=2: K=4 trained − K=4 frozen | +0.7471 | +0.7422 | +0.7402 | +0.6064 | **+0.2969** |
| N=2: K=4 trained − K=0 baseline | +0.7471 | +0.7422 | +0.7275 | +0.6406 | **+0.3721** |
| N=3: K=2 trained − K=0 baseline | +0.7031 | +0.6904 | +0.7119 | +0.4785 | **+0.1357** |

## 3. Decomposed Timing & Throughput (1,024 Independent Learners)

Compile/transpile overhead, steady-state execution, pure QPU circuit execution (`circuits_execution_time_ns`), billed QPU charge, and cloud round-trip wall time are reported separately.

| Condition | JAX cold (JIT+1st) | JAX warm (median) | Aer ideal warm | Aer noisy warm | ibm_fez QPU exec | ibm_fez billed | ibm_fez wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| N=2, K=0 (baseline) | 208.2 ms | **0.066 ms** (15.61M/s) | 2.10 ms (486.7k/s) | 861.9 ms | **268.1 ms** (3.8k/s) | 3000.0 ms | 7442.8 ms |
| N=2, K=1 | 220.4 ms | **0.064 ms** (16.10M/s) | 7.13 ms (143.6k/s) | 712.0 ms | **276.4 ms** (3.7k/s) | 3000.0 ms | 7936.2 ms |
| N=2, K=2 | 227.2 ms | **0.083 ms** (12.39M/s) | 9.28 ms (110.3k/s) | 896.1 ms | **286.9 ms** (3.6k/s) | 3000.0 ms | 7923.0 ms |
| N=2, K=4 | 226.6 ms | **0.106 ms** (9.62M/s) | 15.55 ms (65.8k/s) | 869.3 ms | **307.8 ms** (3.3k/s) | 3000.0 ms | 8051.0 ms |
| N=2, K=4 (frozen control) | 198.5 ms | **0.056 ms** (18.41M/s) | 15.42 ms (66.4k/s) | 723.5 ms | **307.3 ms** (3.3k/s) | 3000.0 ms | 8104.5 ms |
| N=3, K=0 (baseline) | 197.3 ms | **0.056 ms** (18.24M/s) | 3.51 ms (291.8k/s) | 712.9 ms | **270.2 ms** (3.8k/s) | 3000.0 ms | 7953.9 ms |
| N=3, K=2 | 274.4 ms | **0.117 ms** (8.76M/s) | 10.35 ms (98.9k/s) | 904.6 ms | **310.3 ms** (3.3k/s) | 3000.0 ms | 8663.0 ms |

## 4. Circuit Resources & IBM Hardware Provenance

| Condition | Logical Q | Active Q (FakeFez) | Native CZ | Native Depth | Resets | IBM Job ID |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| N=2, K=0 (baseline) | 4 | 3 | 16 | 68 | 2 | `dc81onvm9nnc73d88qfg` |
| N=2, K=1 | 4 | 4 | 45 | 169 | 8 | `dc81opvm9nnc73d88qk0` |
| N=2, K=2 | 4 | 4 | 79 | 276 | 14 | `dc81orph8vic73c8dp20` |
| N=2, K=4 | 4 | 4 | 147 | 490 | 26 | `dc81otph8vic73c8dp6g` |
| N=2, K=4 (frozen control) | 4 | 4 | 124 | 506 | 26 | `dc81p01h8vic73c8dpbg` |
| N=3, K=0 (baseline) | 6 | 5 | 35 | 133 | 3 | `dc81p27m9nnc73d88r7g` |
| N=3, K=2 | 6 | 6 | 163 | 583 | 27 | `dc81p4fm9nnc73d88rd0` |

Total pure QPU circuit execution across all 7 jobs: **2.027 s**; total billed IBM QPU charge time: **21.00 s** (verified via IBM MCP `usage_info_tool`).

## 5. Technical Conclusions

1. **Causal on-QPU resident learning is verified on `ibm_fez`.** With zero host reward feedback during training, `N=2` GHZ fidelity rises from **0.2656** (`K=0`, policy accuracy 4.8%) to **0.7070** at `K=2` (policy accuracy 70.2%, gain **+0.4414**). At `K=4`, the trained circuit outperforms the depth-matched frozen control (490 vs. 506 native depth) by **+0.2969** fidelity (**0.6377** vs. **0.3408**; policy accuracy 66.5% vs. 17.6%), isolating genuine on-device policy updates from circuit-depth or readout bias.
2. **Hardware noise induces a non-monotonic depth–learning trade-off that diverges from offline noise models.** While the exact reference, JAX CPU, ideal Aer, and the offline `FakeFez` noise snapshot all improve monotonically from `K=2` to `K=4` (`FakeFez`: 0.8594 → 0.8955), live `ibm_fez` peaks at `K=2` (0.7070; 79 CZ, 14 resets) and degrades at `K=4` (0.6377; 147 CZ, 26 resets). Beyond two probes, cumulative two-qubit gate, decoherence, and mid-circuit reset errors outweigh the marginal +0.044 ideal learning gain. Scaling to two controllers (`N=3, K=2`; 6 active qubits, 163 CZ, 27 resets) retains a statistically positive gain over `N=3, K=0` (**0.3545** vs. **0.2188**, +0.1357), but falls well below the offline `FakeFez` estimate (0.7207).
3. **Decomposed timing separates classical computation, noisy circuit simulation, and physical QPU execution.** For 1,024 independent learners, warm compiled JAX CPU (**0.056–0.117 ms**) is **2,656×–5,524× faster** than pure `ibm_fez` circuit execution (**268.1–310.3 ms**) and substantially faster than noiseless Aer CPU (2.10–15.55 ms). Conversely, pure `ibm_fez` circuit execution is **2.4×–3.2× faster** than local noisy `FakeFez` Aer CPU simulation (712.0–904.6 ms). End-to-end cloud latency remains dominated by service scheduling, twirling/DD compilation, and network overhead (3.0 s billed QPU charge and 7.44–8.66 s wall time per job).
4. **Engineering scope boundary.** These measurements establish physical feasibility of resident in-circuit RL on small NISQ circuits (4–6 active qubits, <170 native CZ gates) with zero host training round-trips. They confirm no classical speed or fidelity advantage on this structured task and quantitatively explain why deeper workloads in this repository (19-qubit tabular Q-learning, 156-qubit CartPole, and `N=64–78` GHZ control) remain beyond current pre-fault-tolerant coherence budgets.

## 6. Limitations & Honest Interpretation

- **No quantum speed advantage:** On this small structured task (`N=2–3`), compiled JAX CPU executes 1,024 learners in ~0.06–0.12 ms (~9–18M learners/s), orders of magnitude faster than both Aer circuit simulation and physical QPU execution.
- **What JAX vs. QPU actually compares:** JAX runs the classical probabilistic transition model, whereas Aer and IBM hardware execute full physical quantum circuits (including coherent Bell-probe entanglement, mid-circuit resets, and GHZ phase verification).
- **Hardware noise & scale limit:** Real `ibm_fez` hardware demonstrates a clear causal learning jump on small circuits (`N=2, 3`), while deeper circuits in this repository (19-qubit tabular Q-learning with ~10k+ CZ gates, 156-qubit CartPole, or `N=64` GHZ with ~29k CZ gates) remain beyond current NISQ coherence limits.
- **Error mitigation vs. Aer noisy snapshot:** The live `ibm_fez` jobs use dynamical decoupling (`XY4`), gate twirling, and measurement twirling, whereas the offline `FakeFez` Aer noise model uses historical calibration data without twirling/DD.

## 7. Reproduction Commands

```bash
uv sync --group benchmark
uv run --no-sync pytest tests/test_benchmark.py -v
uv run --no-sync python -m benchmark.jax_runner --output results/benchmark/jax_cpu.json
uv run --no-sync python -m benchmark.aer_runner --output results/benchmark/aer_laptop.json
# Requires explicit user authorization and saved IBM credentials:
uv run --no-sync python -m benchmark.ibm_runner --backend ibm_fez --shots 1024 --seed 1729 --output results/benchmark/ibm_qpu.json
uv run --no-sync python -m benchmark.report
```
