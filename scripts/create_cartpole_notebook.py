"""Create the resident CartPole notebook with embedded visual fallbacks."""

from __future__ import annotations

import base64
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
DIAGRAM_PATH = ROOT / "docs/diagrams/cartpole-workflow.mmd"


def _markdown(text: str) -> nbformat.NotebookNode:
    """Embed referenced CartPole PNGs for notebook viewers without Mermaid."""
    cell = nbformat.v4.new_markdown_cell(text)
    filenames = re.findall(r"!\[[^\]]*\]\(\.\./assets/([\w-]+\.png)\)", text)
    for filename in filenames:
        image_path = ROOT / "assets" / filename
        if not image_path.exists():
            raise FileNotFoundError(f"Create the CartPole figure first: {image_path}")
        cell.setdefault("attachments", {})[filename] = {
            "image/png": base64.b64encode(image_path.read_bytes()).decode("ascii")
        }
        cell.source = cell.source.replace(
            f"(../assets/{filename})", f"(attachment:{filename})"
        )
    return cell


def _code(source: str) -> nbformat.NotebookNode:
    """Return an unexecuted code cell."""
    return nbformat.v4.new_code_cell(source)


def build_notebook() -> nbformat.NotebookNode:
    """Build the clean-kernel notebook without executing circuit jobs."""
    mermaid = DIAGRAM_PATH.read_text().rstrip()
    notebook = nbformat.v4.new_notebook()
    notebook.metadata.kernelspec = {
        "display_name": "Python 3 (QPU Resident RL)",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata.language_info = {"name": "python", "version": "3.12"}
    notebook.cells = [
        _markdown(
            "# Resident CartPole-like learning\n\n"
            "This notebook documents a small finite-grid control task. The host "
            "builds the environment map, learner, and fixed episode schedule "
            "before execution. The circuit holds state, action, reward, and Q "
            "updates. The host reads results only after the complete shot. Each "
            "shot starts with a new zero-valued Q table.\n\n"
            "Inputs: the frozen assumptions in `docs/cartpole-contract.md`; "
            "`docs/cartpole-summary.json` when the reviewed archive exists, or "
            "the raw JSON records in `results/cartpole/`; the Python environment "
            "locked by `uv.lock`; and seed 1729 for the small execution cell. "
            "The raw simulator summaries are already observations from earlier "
            "runs. The only new execution in this notebook is a small "
            "$E=0$, $H=1$, four-shot path check.\n\n"
            "The experiment approximates CartPole with coarse quantized states. "
            "It does not demonstrate that standard CartPole-v1 is solved. It "
            "does not submit a real IBM job or claim quantum advantage. See the "
            "[task contract](../docs/cartpole-contract.md) for all constants, "
            "limits, and validation requirements. Start with the "
            "[plain-language guide](../docs/plain-language-guide.md) for the "
            "GPU/VRAM comparison and an explanation without equations."
        ),
        _markdown(
            "## Workflow and device boundary\n\n"
            "![Fixed schedule, resident Q updates, passive evaluation, "
            "and 156-qubit allocation]"
            "(../assets/cartpole_workflow.png)\n\n"
            "Action selection, the finite physics map, the reward bit, and the "
            "selected Q-cell update all run as circuit operations. The reward is "
            "a computational-basis survival bit from the physics gates. It is "
            "not a Bell-probe measurement. Python unrolls the fixed schedule "
            "before submission. No measurement or host callback controls a "
            "training step.\n\n"
            "The diagram source is canonical below. The PNG remains available "
            "for notebook viewers that do not render Mermaid.\n\n"
            "```mermaid\n" + mermaid + "\n```"
        ),
        _markdown(
            "## Finite physics map\n\n"
            "The environment has cart position $x$ (m), cart velocity $v$ "
            "(m/s), pole angle $\\theta$ (rad), and angular velocity $\\omega$ "
            "(rad/s). The left action applies $F=-10$ N; the right action applies "
            "$F=+10$ N. During each action, the same force is held for five "
            "explicit Euler substeps with $\\Delta t=0.02$ s. Let $m_c=1$ kg "
            "be cart mass, $m_p=0.1$ kg pole mass, $\\ell=0.5$ m the pole "
            "half-length, and $g=9.8$ m/s$^2$ gravitational acceleration. For "
            "substep $n$, define $M=m_c+m_p$ and\n\n"
            "$$u_n=\\frac{F+m_p\\ell\\omega_n^2\\sin\\theta_n}{M},\\qquad"
            "\\ddot\\theta_n=\\frac{g\\sin\\theta_n-"
            "\\cos\\theta_n u_n}{"
            "\\ell\\left(\\frac{4}{3}-"
            "\\frac{m_p\\cos^2\\theta_n}{M}\\right)},\\qquad"
            "\\ddot x_n=u_n-"
            "\\frac{m_p\\ell\\ddot\\theta_n\\cos\\theta_n}{M}.$$\n\n"
            "Here $u_n$ is the intermediate horizontal acceleration term, and "
            "$\\ddot x_n$ and $\\ddot\\theta_n$ are cart and angular "
            "accelerations. Position and angle use the old velocities in the "
            "Euler step; velocities use these accelerations:\n\n"
            "$$x_{n+1}=x_n+\\Delta t v_n,\\quad"
            "\\theta_{n+1}=\\theta_n+\\Delta t\\omega_n,\\quad "
            "v_{n+1}=v_n+\\Delta t\\ddot x_n,\\quad"
            "\\omega_{n+1}=\\omega_n+\\Delta t\\ddot\\theta_n.$$\n\n"
            "Stop the held-action update as soon as $|x|>2.4$ m or "
            "$|\\theta|>12^\\circ$. Quantize the endpoint to the nearest of "
            "four declared centers per coordinate; exact distance ties choose "
            "the lower code. The circuit runs this finite map as gates. These "
            "equations define the model; they do not establish accuracy between "
            "grid centers or against the continuous Gymnasium task."
        ),
        _code(
            "import json\nfrom pathlib import Path\nfrom runpy import run_path\n\n"
            "from IPython.display import Image, display\n\n"
            "from qpu_rl.execution import versions\n\n"
            "root = Path.cwd()\n"
            "if not (root / 'pyproject.toml').exists():\n"
            "    root = root.parent\n"
            "assert (root / 'pyproject.toml').exists()\n"
            "plot_tools = run_path(str(root / 'scripts/plot_cartpole.py'))\n"
            "summary_path = root / 'docs/cartpole-summary.json'\n"
            "if summary_path.exists():\n"
            "    summary_source = str(summary_path.relative_to(root))\n"
            "else:\n"
            "    summary_path = None\n"
            "    summary_source = 'results/cartpole/*.json'\n"
            "conditions = plot_tools['load_cartpole_conditions'](summary_path)\n"
            "{'evidence_input': summary_source,\n"
            " 'conditions_found': len(conditions),\n"
            " 'package_versions': versions()}"
        ),
        _markdown(
            "## State abstraction and integer Q update\n\n"
            "The environment state has four two-bit coordinates. Let $c_i\\in"
            "\\{0,1,2,3\\}$ be coordinate code $i$, ordered as cart position, "
            "cart velocity, pole angle, and pole angular velocity. Each code "
            "selects one representative from its coordinate grid. Its units are "
            "m, m/s, rad, and rad/s in that order. Let $o_i=\\lfloor c_i/2\\rfloor$ "
            "be the code's most-significant bit. The policy observation is\n\n"
            "$$\no=\\sum_{i=0}^{3}2^i o_i\\in\\{0,\\ldots,15\\}.\n$$\n\n"
            "This observation is the address used by the Q table. It keeps the "
            "four sign bits in the existing environment registers."
        ),
        _markdown(
            "Let $a\\in\\{0,1\\}$ denote left or right force. Let $r\\in\\{0,1\\}$ "
            "be the reward bit, $d'\\in\\{0,1\\}$ the next terminal flag, and "
            "$Q(o,a)\\in\\{0,\\ldots,7\\}$ the unsigned three-bit table value. "
            "For an active transition, the stored value is replaced by\n\n"
            "$$Q(o,a)\\leftarrow\\begin{cases}"
            "r,&d'=1,\\\\"
            "\\min\\left(7, r+\\max_{a'\\in\\{0,1\\}}Q(o',a')\\right),&d'=0."
            "\\end{cases}$$\n\n"
            "Here $o'$ is the four-bit observation of the next physical state, "
            "$a'$ ranges over its two actions, and $\\leftarrow$ means overwrite "
            "the selected table entry. This uses learning rate $\\alpha=1$ and "
            "discount $\\gamma=1$. A terminal target does not bootstrap. For a "
            "nonterminal transition, the reward plus the next-state maximum is "
            "clipped at seven because each table entry has only three bits. An "
            "old terminal flag skips the update. The four sign bits alias "
            "different physical grid states, so the learner is state-abstracted.\n\n"
            "Each active macro-step earns one point, including a step that ends "
            "in physical failure. An already terminal state earns zero. The "
            "default training schedule has six steps; its last scheduled step "
            "sets the next terminal flag so the target does not bootstrap beyond "
            "the horizon. Evaluation records physical failure separately from "
            "this fixed time limit."
        ),
        _code("from qpu_rl.cartpole_environment import model_spec\n\nmodel_spec()"),
        _markdown(
            "## Archived simulation means\n\n"
            "This plot uses only completed primary H=6 basis-simulator rows. "
            "Markers show archived means against training episode count. Colors "
            "identify horizon; "
            "circles identify learning-enabled runs and squares identify frozen "
            "Q-table controls. Vertical bars show the interval already supplied "
            "with each condition. They are pointwise bounds or intervals, not a "
            "simultaneous band. The helper does not pool rows, fit a trend, or "
            "fill in missing runs. An incomplete condition has no plotted mean.\n\n"
            "![Archived learning-enabled and frozen-control returns "
            "with pointwise intervals]"
            "(../assets/cartpole_learning.png)\n\n"
            "Interpretation is limited by the reported sample size and the "
            "state aliasing. These points do not imply that the learner improves "
            "with more episodes. Compare conditions only when their horizon, "
            "start-state schedule, and shot count are appropriate for that "
            "comparison."
        ),
        _code(
            "figure_path = plot_tools['make_learning_figure'](\n"
            "    summary_path, root / 'assets/cartpole_learning.png')\n"
            "display(Image(filename=str(figure_path)))\n\n"
            "completed, missing_conditions = plot_tools[\n"
            "    'load_primary_cartpole_conditions'](\n"
            "    summary_path)\n"
            "display([{'episodes': row['episodes'], 'horizon': row['horizon'],\n"
            "          'learning_enabled': row['learning_enabled'],\n"
            "          'status': row['status'], 'shots': row['shots'],\n"
            "          'mean_return': row['mean'],\n"
            "          'pointwise_interval': row['interval'],\n"
            "          'source': row['source']}\n"
            "         for row in completed])\n"
            "display({'primary_conditions_omitted_without_estimate':\n"
            "         [{'episodes': row['episodes'],\n"
            "           'status': row['missing_reason']}\n"
            "          for row in missing_conditions]})"
        ),
        _markdown(
            "## Small circuit path check\n\n"
            "The next cell submits only four shots for $E=0$ training episodes "
            "and one evaluation step. It checks circuit construction, one-shot "
            "MPS execution, passive trajectory decoding, and the independent "
            "transition reference. It does not test learning because $E=0$. "
            "Each shot starts with the zero table. The simulator uses matrix "
            "product states. This narrow check is not the primary experiment, a "
            "noise study, a performance comparison, or a hardware result."
        ),
        _code(
            "from qpu_rl.cartpole_circuit import (\n"
            "    CartPoleExperiment,\n"
            "    build_cartpole_circuit,\n"
            "    decode_cartpole_count,\n"
            "    summarize_cartpole_counts,\n"
            ")\n"
            "from qpu_rl.cartpole_reference import encode_state, transition\n"
            "from qpu_rl.large_execution import execute_large_simulator\n\n"
            "SEED = 1729\n"
            "fresh_config = CartPoleExperiment(episodes=0, horizon=1)\n"
            "fresh_circuit = build_cartpole_circuit(fresh_config)\n"
            "fresh_run = execute_large_simulator(\n"
            "    fresh_circuit, shots=4, seed=SEED)\n"
            "fresh_summary = summarize_cartpole_counts(\n"
            "    fresh_run['counts'], fresh_config)\n"
            "agreement = 0\n"
            "for bits, count in fresh_run['counts'].items():\n"
            "    decoded = decode_cartpole_count(bits, fresh_config)\n"
            "    step = decoded['trajectory'][0]\n"
            "    state_codes = tuple((step['state'] >> (2 * i)) & 3\n"
            "                        for i in range(4))\n"
            "    next_codes, done, reward = transition(\n"
            "        state_codes, False, step['action'])\n"
            "    reference = (encode_state(next_codes), int(done), reward)\n"
            "    observed = (step['next_state'], step['physical_done'],\n"
            "                step['reward'])\n"
            "    agreement += count * (reference == observed)\n"
            "assert fresh_run['host_training_feedback_calls'] == 0\n"
            "fresh_report = {\n"
            "    'episodes': fresh_config.episodes,\n"
            "    'horizon': fresh_config.horizon,\n"
            "    'shots': fresh_summary['shots'],\n"
            "    'mean_evaluation_return': fresh_summary['mean_evaluation_return'],\n"
            "    'pointwise_95_percent_interval':\n"
            "        fresh_summary['mean_return_95_percent_hoeffding_interval'],\n"
            "    'logical_qubits': fresh_circuit.num_qubits,\n"
            "    'independent_transition_agreement':\n"
            "        agreement / fresh_summary['shots'],\n"
            "    'host_training_feedback_calls':\n"
            "        fresh_run['host_training_feedback_calls'],\n"
            "    'simulator': fresh_run['simulator']['method'],\n"
            "}\n"
            "fresh_report"
        ),
        _code(
            "if summary_path is not None:\n"
            "    archived = json.loads(summary_path.read_text())\n"
            "    display({\n"
            "        'paired_ideal_model_comparison': archived['paired_comparison'],\n"
            "        'full_native_compilation': archived.get('full_native_profile'),\n"
            "        'model_accuracy_diagnostics': archived['model_diagnostics'],\n"
            "        'additional_checks': [\n"
            "            {'series': row['case']['series'],\n"
            "             'status': row['status']}\n"
            "            for row in archived['conditions']\n"
            "            if row['case']['series'] not in ('learning', 'frozen')\n"
            "        ],\n"
            "    })"
        ),
        _markdown(
            "## Width and limits\n\n"
            "The circuit uses 96 Q-table qubits, 16 current/next environment "
            "qubits, four action/reward/done flags, and 40 shared scratch qubits. "
            "The total logical width is 156. The policy reads the four existing "
            "coordinate most-significant bits. It does not allocate another "
            "observation register.\n\n"
            "The environment uses a nonuniform four-value grid for each physical "
            "coordinate, a five-substep Euler hold per action, and early physical "
            "termination. Its state and the Q table are finite-precision. A "
            "finite model and an independent numerical reference can be checked "
            "exhaustively. Neither check establishes fidelity to a continuous "
            "plant beyond the declared grid and constants.\n\n"
            "The recorded diagnostics expose a specific limit: accumulated cart "
            "travel is lost at this resolution. Only the two central position "
            "codes are reachable from the declared starts, and no row exits the "
            "track. This is short pole balance with coarse cart state. More "
            "precision or residual accumulators are needed for faithful travel.\n\n"
            "Under the declared train/evaluation split, five of the eight "
            "held-out evaluation start observations (`[1, 5, 7, 9, 15]`, 62.5%) "
            "are never visited during training, leaving their tabular Q-rows "
            "at `(0, 0)` and forcing uniform tie-breaking at step 0. The exact "
            "random baseline on held-out starts is 4.2500, compared with a "
            "6.0000 ceiling for an optimal deterministic 16-state sign-aliased "
            "policy.\n\n"
            "Primary runs execute the same circuit with the audited specialized "
            "Qiskit basis-trajectory backend. It interprets only supported gates "
            "and fresh coin operations; it never calls the Python physics or "
            "learner functions. Aer provides independent small checks. "
            "Full-length native compilation and calibration-noise validation "
            "timed out at their declared 180-second budgets.\n\n"
            "The learner stores classical integer values in computational-basis "
            "qubits. Gates implement ordinary table lookup and update. The width "
            "budget is not evidence of algorithmic quantum advantage. Simulator "
            "success or offline target compilation does not establish useful "
            "performance on noisy hardware. No real job is submitted."
        ),
        _markdown(
            "## Reproduction\n\n"
            "From the repository root, regenerate the notebook figures with:\n\n"
            "```bash\n"
            "uv run python scripts/plot_cartpole.py\n"
            "uv run python scripts/create_cartpole_notebook.py\n"
            "```\n\n"
            "Run a bounded sample only when needed. The CLI writes a result file "
            "after the whole circuit finishes:\n\n"
            "```bash\n"
            "uv run python -m qpu_rl.cartpole_cli --episodes 0 --horizon 1 "
            "--shots 4 --output results/cartpole/demo.json\n"
            "```\n\n"
            "The main experiment has a fixed schedule and can be substantially "
            "larger. See the contract and reviewed summary for the declared "
            "conditions, sample sizes, incomplete runs, and limits."
        ),
    ]
    return notebook


def main() -> None:
    """Write a fresh notebook with no saved cell outputs."""
    destination = ROOT / "notebooks/03_resident_cartpole.ipynb"
    destination.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    nbformat.write(notebook, destination)
    print(f"Wrote {destination} with {len(notebook.cells)} unexecuted cells.")


if __name__ == "__main__":
    main()
