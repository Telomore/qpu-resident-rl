"""Create the clean-kernel notebook for the many-qubit control extension."""

import base64
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat

ROOT = Path(__file__).resolve().parents[1]
MERMAID_PATH = ROOT / "docs/diagrams/resident-workflow.mmd"


def _write_equation_figure() -> None:
    """Render the model equations with definitions for notebook inspection."""
    figure = plt.figure(figsize=(9.2, 3.6))
    figure.text(
        0.04,
        0.83,
        r"$c_i\in\{0,1,2,3\},\qquad a_i=0\ (c_i<2),\quad a_i=1\ (c_i\geq2)$",
        fontsize=14,
    )
    figure.text(
        0.04,
        0.63,
        r"$\mathrm{P}(r_i=1\mid a_i=g_i)=1,\qquad "
        r"\mathrm{P}(r_i=1\mid a_i\ne g_i)=\frac{1}{4}$",
        fontsize=14,
    )
    figure.text(
        0.04,
        0.42,
        r"$\mathbb{E}[F_N]=\frac{1}{4}+\frac{3}{4}\prod_{i=0}^{N-2}p_i,"
        r"\qquad p_i=\mathrm{P}(a_i=g_i)$",
        fontsize=14,
    )
    figure.text(
        0.04,
        0.21,
        r"$W_2(N)=N+2(N-1)+3=3N+1,\qquad "
        r"W_1(N)=N+(N-1)+1=2N$",
        fontsize=13,
    )
    figure.text(
        0.04,
        0.035,
        "N: system qubits; i: edge; c: two-bit confidence; a: selected action; "
        "g: good action; r: physical probe reward; p: edge correctness probability; "
        "F: GHZ fidelity; W₂: 2-bit width; W₁: 1-bit width.",
        fontsize=8.5,
    )
    figure.savefig(ROOT / "assets/large_update.png", dpi=190, bbox_inches="tight")
    plt.close(figure)


def _markdown(text: str) -> nbformat.NotebookNode:
    """Embed project figures so notebook exports keep their visual overview."""
    cell = nbformat.v4.new_markdown_cell(text)
    for filename in re.findall(r"!\[[^\]]*\]\(\.\./assets/([\w-]+\.png)\)", text):
        cell.setdefault("attachments", {})[filename] = {
            "image/png": base64.b64encode(
                (ROOT / "assets" / filename).read_bytes()
            ).decode("ascii")
        }
        cell.source = cell.source.replace(
            f"(../assets/{filename})", f"(attachment:{filename})"
        )
    return cell


def _code(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(text)


def main() -> None:
    """Write the notebook and its rendered equations to the repository."""
    _write_equation_figure()
    notebook = nbformat.v4.new_notebook()
    notebook.metadata.kernelspec = {
        "display_name": "Python 3 (QPU Resident RL)",
        "language": "python",
        "name": "python3",
    }
    notebook.cells = [
        _markdown(
            "# Local quantum control, then global GHZ evaluation\n\n"
            "This notebook documents the many-qubit extension. Each nearest-"
            "neighbor edge receives a local Bell probe. A two-bit confidence "
            "policy learns which of two physical gates makes the target Bell "
            "state. After local calibration, the selected gates prepare a chain "
            "GHZ candidate. An inverse preparation maps target fidelity to the "
            "probability of measuring all system bits as zero.\n\n"
            "This is local training followed by global assembly. The finite "
            "two-bit policy is not a neural network or end-to-end global "
            "reinforcement learning. Each shot is a new full training run. The "
            "host does not read reward or change policy between training steps.\n\n"
            "Inputs: the reviewed `docs/large-summary.json` when present; otherwise "
            "the source run report in `results/large_scaling/report.json`; the "
            "optional archived target profile in `docs/advocate-summary.json`; "
            "Python and package versions from `uv.lock`; fixed seed 1729; and the "
            "local circuit contract. A fresh N=4, K=4, 64-shot MPS simulation "
            "checks the path from circuit construction through count decoding. "
            "No real QPU job is used.\n\n"
            "Read [the many-qubit contract](../docs/large-system-contract.md) and "
            "[the implementation architecture](../docs/architecture.md) for "
            "full assumptions and limits."
        ),
        _markdown(
            "## Visual workflow and Mermaid overview\n\n"
            "![Host setup, resident training, and terminal GHZ evaluation]"
            "(../assets/resident_workflow.png)\n\n"
            "The blue region contains circuit operations. Aer simulates these "
            "operations on a classical computer. The policy/reward loop follows "
            "a fixed schedule unrolled before submission. The host reads only "
            "final results. Reset the system after training and keep learned "
            "memory for evaluation. The inverse GHZ check consumes the candidate. "
            "Each shot trains a new independent agent.\n\n"
            "The Mermaid source below is shared with the [workflow walkthrough]"
            "(../docs/workflow.md). The image above also works in viewers that "
            "do not render Mermaid.\n\n```mermaid\n"
            + MERMAID_PATH.read_text().rstrip()
            + "\n```"
        ),
        _code(
            "import json\nfrom fractions import Fraction\nfrom pathlib import Path\n"
            "from runpy import run_path\n\n"
            "from IPython.display import Image, Markdown, display\n\n"
            "from qpu_rl.execution import versions\n"
            "from qpu_rl.large_circuit import (\n"
            "    LargeExperiment,\n"
            "    build_large_circuit,\n"
            "    summarize_large_counts,\n)\n"
            "from qpu_rl.large_execution import execute_large_simulator, "
            "profile_large_target\n"
            "from qpu_rl.large_reference import expected_metrics\n\n"
            "root = Path.cwd()\n"
            "if not (root / 'pyproject.toml').exists():\n    root = root.parent\n"
            "assert (root / 'pyproject.toml').exists()\n"
            "# Jupyter can start its kernel in the notebook's directory.\n"
            "plot_helpers = run_path(str(root / 'scripts/plot_large_scaling.py'))\n"
            "make_scaling_figure = plot_helpers['make_scaling_figure']\n"
            "SEED = 1729\n"
            "summary_path = root / 'docs/large-summary.json'\n"
            "if not summary_path.exists():\n"
            "    summary_path = root / 'results/large_scaling/report.json'\n"
            "summary = json.loads(summary_path.read_text())\n"
            "conditions = summary.get('conditions', summary.get('results', []))\n"
            "env_versions = versions()\n"
            "summary_name = str(summary_path.relative_to(root))\n"
            "{'summary_input': summary_name,\n"
            " 'seed': SEED,\n"
            " 'versions': env_versions,\n"
            " 'conditions_available': len(conditions)}"
        ),
        _markdown(
            "## Policy, reward, and resource equations\n\n"
            "Let $N\\geq2$ be an integer system size. The edge index is "
            "$i\\in\\{0,\\ldots,N-2\\}$. Actions $a_i$, good-action labels $g_i$, "
            "and rewards $r_i$ are binary. Probabilities $p_i$ and fidelity $F_N$ "
            "are dimensionless values in $[0,1]$. Widths count qubits.\n\n"
            "For each edge, the controller stores a saturating confidence value "
            r"$c_i\in\{0,1,2,3\}$. The most significant confidence bit is the "
            "action: values 0 and 1 select action 0, while 2 and 3 select action 1. "
            "A Bell probe creates a physical reward from the decoded pair. A good "
            "action succeeds with probability 1. A wrong action succeeds with "
            "probability 1/4. The learner updates only that edge's confidence.\n\n"
            "The exact reference treats edge contexts as independent. With $p_i$ "
            "as the probability that edge $i$ selects its good action, the "
            "expected global fidelity follows from the action bank: all edges "
            "correct gives fidelity 1; any incorrect edge gives 1/4. This result "
            "is for the ideal factorized model. It does not apply to arbitrary "
            "correlated hardware noise.\n\n"
            "The circuit has $N$ system qubits, $2(N-1)$ policy-memory qubits, and "
            "three shared work qubits: two update bits and one reward bit. The "
            "policy memory and circuit width grow linearly.\n\n"
            "The optional compact mode stores one action bit per edge. It holds "
            "the action after reward success and switches after reward failure. "
            "This fail-switch rule is a different controller and update rule. It "
            "is not the same confidence policy with a bit removed. It uses "
            "$N-1$ learned bits and one shared reward bit, for width $W_1(N)=2N$. "
            "The default two-bit confidence mode has width $W_2(N)=3N+1$.\n\n"
            "![Rendered policy, reward, fidelity, and width equations](../assets/"
            "large_update.png)\n\n"
            "The equation figure defines $N$, edge index $i$, confidence $c_i$, "
            "action $a_i$, good action $g_i$, physical reward $r_i$, correctness "
            "probability $p_i$, target fidelity $F_N$, and widths $W_2(N)$ and "
            "$W_1(N)$."
        ),
        _markdown(
            "## Reviewed ideal-simulator evidence\n\n"
            "The next cell recomputes exact expectations with the package's "
            "independent Markov references for both controller modes. "
            "Orange points show sampled "
            "all-zero target-projection rates. Their bars are 95% Wilson "
            "intervals. Blue lines show exact expectations. Resource labels give "
            "compiled total width $W$ and active qubits $A$. Missing or timed-out "
            "conditions have no observed point. The compact one-bit fail-switch "
            "baseline and K=8 sample appear separately at N=64. The N=64 "
            "two-bit confidence result is a 16-shot retry after the 64-shot run "
            "timed out. Treat this sparse stress pilot with caution. Its Wilson "
            "interval is wide. It does not support an accuracy claim."
        ),
        _code(
            "exact_rows = []\n"
            "for row in conditions:\n"
            "    case = row.get('case', row.get('config', row))\n"
            "    result = row.get('result', row)\n"
            "    result_config = result.get('config', {})\n"
            "    n = case.get('n', case.get('system_qubits'))\n"
            "    k = case.get('episodes')\n"
            "    if n is None or k is None:\n        continue\n"
            "    series = case.get('series', '')\n"
            "    policy_bits = case.get('policy_bits', result_config.get(\n"
            "        'policy_bits', 1 if series == 'compact_scale' else 2))\n"
            "    labels = case.get('good_actions', result_config.get('good_actions'))\n"
            "    metrics = expected_metrics(\n"
            "        int(n), int(k), good_actions=labels,\n"
            "        learning_enabled=not case.get('freeze', False),\n"
            "        invert_reward=case.get('invert',\n"
            "                             case.get('invert_reward', False)),\n"
            "        policy_bits=policy_bits,\n"
            "    )\n"
            "    expected = Fraction(metrics['global_fidelity'])\n"
            "    if case.get('phase', case.get('phase_flip', False)):\n"
            "        expected = Fraction(1, 4) * (\n"
            "            1 - Fraction(metrics['all_edges_correct_probability'])\n"
            "        )\n"
            "    observed = result.get('summary', row.get('summary', {}))\n"
            "    observed = observed.get('observed_ghz_fidelity')\n"
            "    controller = (\n"
            "        '1-bit fail-switch' if policy_bits == 1 else '2-bit confidence'\n"
            "    )\n"
            "    exact_rows.append({'series': series, 'controller': controller,\n"
            "                       'policy_bits': policy_bits,\n"
            "                       'N': n, 'K': k,\n"
            "                       'expected_exact': str(expected),\n"
            "                       'observed_simulation': observed,\n"
            "                       'status': row.get('status', 'summary')})\n"
            "exact_rows"
        ),
        _code(
            "figure_path = make_scaling_figure(summary_path, root / "
            "'assets/large_scaling.png')\n"
            "display(Image(filename=str(figure_path)))"
        ),
        _markdown(
            "## Fresh small simulation\n\n"
            "This cell builds the complete local-training and global-evaluation "
            "circuit before execution. The simulator uses matrix product states "
            "with no forced bond-dimension cap. The low cost here comes from "
            "the structured, low-entanglement circuit. It is not evidence for "
            "arbitrary many-body simulation performance or quantum advantage."
        ),
        _code(
            "fresh_config = LargeExperiment(system_qubits=4, episodes=4)\n"
            "fresh_circuit = build_large_circuit(fresh_config)\n"
            "fresh_run = execute_large_simulator(fresh_circuit, shots=64, seed=SEED)\n"
            "fresh_summary = summarize_large_counts(\n"
            "    fresh_run['counts'], fresh_config\n)\n"
            "fresh_exact = expected_metrics(4, 4)\n"
            "assert fresh_run['host_training_feedback_calls'] == 0\n"
            "fresh_interval = fresh_summary['fidelity_wilson_95_percent_interval']\n"
            "host_feedback = fresh_run['host_training_feedback_calls']\n"
            "{'system_qubits': fresh_config.system_qubits,\n"
            " 'episodes_per_edge': fresh_config.episodes,\n"
            " 'shots': fresh_summary['shots'],\n"
            " 'observed_ghz_fidelity': fresh_summary['observed_ghz_fidelity'],\n"
            " 'wilson_95_percent_interval': fresh_interval,\n"
            " 'independent_exact_expectation': fresh_exact['global_fidelity'],\n"
            " 'policy_bits_per_edge': fresh_config.policy_bits,\n"
            " 'circuit_width': fresh_circuit.num_qubits,\n"
            " 'host_training_feedback_calls': host_feedback,\n"
            " 'execution_seconds': fresh_run['execution_seconds']}"
        ),
        _markdown(
            "## Hardware capacity and limits\n\n"
            "Target compatibility is a separate question from simulator success. "
            "The default N=64 two-bit confidence circuit needs $3N+1=193$ qubits. "
            "The bundled FakeTorino target has 133 physical qubits, so that "
            "circuit exceeds its capacity. The one-bit fail-switch circuit has "
            "width $2N=128$ and fits by qubit count. Capacity alone does not "
            "establish successful target compilation. These modes use different "
            "policies. The archived profile records the compact N=64 circuit "
            "as instruction-compatible. Its selected placement uses 130 physical "
            "qubits, 29,325 native CZ gates, and a 4.496 ms duration lower bound. "
            "This is a historical target estimate, not a hardware result. The "
            "notebook does not submit hardware jobs. The "
            "MPS calculation tests a structured low-entanglement family, not "
            "arbitrary many-body states. The confidence controller is a small "
            "finite-state policy, not an end-to-end global RL agent."
        ),
        _code(
            "target_profile = summary.get('target_profiles', {})\n"
            "target_capacity = target_profile.get('target_capacity_qubits', 133)\n"
            "target_rows = []\n"
            "for profile in target_profile.get('cases', []):\n"
            "    if profile.get('system_qubits') != 64:\n        continue\n"
            "    width = profile['required_circuit_qubits']\n"
            "    policy_bits = profile.get(\n"
            "        'policy_bits', 1 if width == 128 else 2)\n"
            "    target_rows.append({\n"
            "        'controller': (\n"
            "            '1-bit fail-switch' if policy_bits == 1 else\n"
            "            '2-bit confidence'),\n"
            "        'required_circuit_qubits': width,\n"
            "        'available_target_qubits': profile['available_target_qubits'],\n"
            "        'status': profile['status'],\n"
            "        'instruction_compatible': profile.get('instruction_compatible'),\n"
            "        'active_physical_qubits': profile.get('active_physical_qubits'),\n"
            "        'cz_gates': (profile.get('native_gates') or {}).get('cz'),\n"
            "        'duration_lower_bound_seconds':\n"
            "            profile.get('duration_lower_bound_seconds'),\n"
            "    })\n"
            "if not target_rows:\n"
            "    n64_circuit = build_large_circuit(\n"
            "        LargeExperiment(system_qubits=64, episodes=0))\n"
            "    capacity = profile_large_target(n64_circuit, seed=SEED)\n"
            "    target_rows.append({\n"
            "        'controller': '2-bit confidence',\n"
            "        'required_circuit_qubits': n64_circuit.num_qubits,\n"
            "        'available_target_qubits': capacity.get('available_qubits'),\n"
            "        'status': capacity['status'],\n"
            "        'instruction_compatible': capacity['instruction_compatible'],\n"
            "    })\n"
            "{'target': target_profile.get('target', 'FakeTorino'),\n"
            " 'target_capacity_qubits': target_capacity,\n"
            " 'snapshot': target_profile.get('cases', [{}])[0].get(\n"
            "     'historical_snapshot'),\n"
            " 'system_64_profiles': target_rows}"
        ),
        _markdown(
            "## Width budget for a 156-qubit Heron target\n\n"
            "IBM's public compute page lists 156-qubit Heron systems. This notebook "
            "uses `FakeKingston`, a local Fake Provider snapshot, for offline "
            "compilation checks. A fake backend is not a live QPU and does not "
            "establish access to a live system. The user's IBM account, plan, and "
            "region access are not verified here. The Advocate FAQ describes "
            "tier-based increases in compute access. It does not promise access "
            "to a specific backend. See the [IBM compute fleet]"
            "(https://quantum.cloud.ibm.com/computers?type=Heron), [Fake Provider "
            "documentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit-ibm-"
            "runtime/fake-provider), and [IBM Quantum Advocate FAQ]"
            "(https://www.ibm.com/downloads/documents/us-en/12f5a71116cdc15e).\n\n"
            "The compact fail-switch width is $W_1(N)=2N$. At $N=78$, it uses the "
            "full 156-qubit width budget. The two-bit confidence width is "
            "$W_2(N)=3N+1$. At $N=51$, it uses width 154, with two qubits of "
            "width headroom. "
            "These are register-width bounds. They do not establish successful "
            "compilation, routing cost, runtime, or hardware access. The two modes "
            "use different controllers.\n\n"
            "The archive now records more than register-width fit. It includes "
            "successful compilation to the FakeKingston snapshot's native ISA "
            "and ideal simulation of those transpiled circuits. These are offline "
            "results. They do not show that a real device is accessible or that "
            "the circuits ran on hardware. The next cell reads the optional "
            "`docs/advocate-summary.json` archive and displays a concise four-run "
            "results and native-resource table. See the [reviewed target report]"
            "(../docs/advocate-target.md) for the source, snapshot, and limits."
        ),
        _code(
            "advocate_summary_path = root / 'docs/advocate-summary.json'\n"
            "if advocate_summary_path.exists():\n"
            "    advocate_summary = json.loads(advocate_summary_path.read_text())\n"
            "    target_metadata = advocate_summary.get('target', {})\n"
            "    selected_target = target_metadata.get(\n"
            "        'target_selection', target_metadata)\n"
            "    access_metadata = advocate_summary.get('access', {})\n"
            "    display({\n"
            "        'summary_input': str(advocate_summary_path.relative_to(root)),\n"
            "        'target': selected_target.get(\n"
            "            'fake_class', selected_target.get('name', 'unknown')),\n"
            "        'programming_capacity_qubits': selected_target.get(\n"
            "            'programming_capacity'),\n"
            "        'snapshot_date': selected_target.get('snapshot_date'),\n"
            "        'offline_snapshot': selected_target.get('offline'),\n"
            "        'device_access_verified': not selected_target.get(\n"
            "            'access_unverified', True),\n"
            "        'Advocate_entitlement_verified': access_metadata.get(\n"
            "            'advocate_entitlement_verified', False),\n"
            "        'access_check_note': access_metadata.get('reason'),\n"
            "        'hardware_jobs_submitted': access_metadata.get(\n"
            "            'hardware_jobs_submitted', 0),\n"
            "        'seed': advocate_summary.get('seed'),\n"
            "    })\n"
            "    archive_conditions = advocate_summary.get(\n"
            "        'conditions', advocate_summary.get('results', []))\n"
            "    native_rows = []\n"
            "    for condition in archive_conditions:\n"
            "        run = condition.get('result', condition)\n"
            "        case = condition.get('case', run.get('config', {}))\n"
            "        config = run.get('config', {})\n"
            "        run_summary = run.get('summary', condition.get('summary', {}))\n"
            "        if condition.get('status', 'completed') != 'completed':\n"
            "            continue\n"
            "        bits = int(case.get(\n"
            "            'policy_bits', config.get('policy_bits', 2)))\n"
            "        system_size = case.get(\n"
            "            'system_qubits', case.get('n', config.get('system_qubits')))\n"
            "        if system_size is None:\n"
            "            continue\n"
            "        probes = case.get('episodes', config.get('episodes', 0))\n"
            "        learning = case.get(\n"
            "            'learning_enabled',\n"
            "            config.get('learning_enabled', probes > 0))\n"
            "        controller = (\n"
            "            '1-bit fail-switch' if bits == 1 else '2-bit confidence'\n"
            "        )\n"
            "        mode = 'trained' if learning else 'frozen'\n"
            "        resources = run.get('resources', {})\n"
            "        target_result = run.get('target', {})\n"
            "        if not resources:\n"
            "            resources = target_result.get('resources', {})\n"
            "        operations = resources.get('operations', {})\n"
            "        native_cz = operations.get(\n"
            "            'cz', resources.get('native_gates', {}).get(\n"
            "                'cz', resources.get('two_qubit_gates')))\n"
            "        shots = condition.get(\n"
            "            'shots', run.get('shots', run_summary.get('shots')))\n"
            "        successes = run_summary.get(\n"
            "            'global_target_projection_successes')\n"
            "        fidelity = run_summary.get('observed_ghz_fidelity')\n"
            "        interval = run_summary.get(\n"
            "            'fidelity_wilson_95_percent_interval')\n"
            "        exact_fidelity = condition.get('expected_fidelity')\n"
            "        if exact_fidelity is None:\n"
            "            exact_fidelity = condition.get('exact', {}).get(\n"
            "                'global_fidelity')\n"
            "        target_duration = target_result.get(\n"
            "            'duration_lower_bound_seconds')\n"
            "        native_rows.append({\n"
            "            'sort': (bits, int(system_size), int(probes)),\n"
            "            'policy': f'{controller}, {mode}',\n"
            "            'N': int(system_size),\n"
            "            'K': int(probes),\n"
            "            'successes': (f'{successes}/{shots}'\n"
            "                          if successes is not None and shots else '—'),\n"
            "            'fidelity': (f'{fidelity:.3f}'\n"
            "                         if fidelity is not None else '—'),\n"
            "            'exact_fidelity': (f'{exact_fidelity:.6f}'\n"
            "                               if isinstance(\n"
            "                                   exact_fidelity, (int, float))\n"
            "                               else exact_fidelity or '—'),\n"
            "            'wilson_95': (f'{interval[0]:.3f}–{interval[1]:.3f}'\n"
            "                          if interval else '—'),\n"
            "            'width_active': (\n"
            "                f\"{resources.get('width', '—')} / \"\n"
            "                f\"{resources.get('active_qubits', '—')}\"),\n"
            "            'native_CZ': native_cz if native_cz is not None else '—',\n"
            "            'depth': resources.get('depth', '—'),\n"
            "            'ISA': ('yes' if target_result.get(\n"
            "                'instruction_compatible') else 'no'),\n"
            "            'duration_ms': (f'{1000 * target_duration:.3f}'\n"
            "                            if target_duration is not None else '—'),\n"
            "        })\n"
            "    native_rows.sort(key=lambda row: row['sort'])\n"
            "    table_columns = [\n"
            "        'Controller', 'N', 'K', 'all-zero / shots', 'F', 'exact F',\n"
            "        'Wilson 95%', 'width / active', 'native CZ', 'depth', 'ISA',\n"
            "        'duration LB (ms)',\n"
            "    ]\n"
            "    table_header = '| ' + ' | '.join(table_columns) + ' |\\n'\n"
            "    table_header += '| ' + ' | '.join(['---'] * len(table_columns))\n"
            "    table_header += ' |'\n"
            "    table_rows = [\n"
            "        '| ' + ' | '.join(str(row[key]) for key in (\n"
            "            'policy', 'N', 'K', 'successes', 'fidelity',\n"
            "            'exact_fidelity', 'wilson_95', 'width_active',\n"
            "            'native_CZ', 'depth', 'ISA', 'duration_ms')) + ' |'\n"
            "        for row in native_rows\n"
            "    ]\n"
            "    caption = (\n"
            "        'Ideal native-ISA simulator runs. N is system size; K is '\n"
            "        'training probes per edge.'\n"
            "    )\n"
            "    display(Markdown(\n"
            "        caption + '\\n\\n' + table_header + '\\n' +\n"
            "        '\\n'.join(table_rows)\n"
            "    ))\n"
            "else:\n"
            "    display({\n"
            "        'summary_input': str(advocate_summary_path.relative_to(root)),\n"
            "        'status': 'not available',\n"
            "        'note': 'Run and archive the offline target-profile workflow.'\n"
            "    })"
        ),
        _markdown(
            "## Reproduction\n\n"
            "Regenerate the bounded scaling report from the repository root with:\n\n"
            "```bash\n"
            "uv run python scripts/run_large_scaling.py\n"
            "uv run python scripts/create_large_notebook.py\n"
            "uv run python scripts/plot_large_scaling.py\n"
            "uv run python scripts/run_advocate_target.py --shots 64 --timeout 180\n"
            "uv run python scripts/archive_advocate_results.py\n"
            "```\n\n"
            "The large run can take longer than the small fresh check. Read the "
            "status for every condition. A timeout is a missing simulated result, "
            "not a zero fidelity. The Advocate commands compile and simulate four "
            "frozen and trained conditions on the local snapshot, then archive "
            "them to `docs/advocate-summary.json` and `docs/advocate-target.md`. "
            "The plotted exact curves are reference values; they are not "
            "experimental observations."
        ),
    ]
    destination = ROOT / "notebooks/02_many_qubit_control.ipynb"
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, destination)
    print(destination)


if __name__ == "__main__":
    main()
