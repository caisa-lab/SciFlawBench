<div align="center">

# SciFlawBench

**🔬 An agentic benchmark for measuring whether AI agents can reliably complete real scientific tasks. 🔭**

</div>

---

## What is SciFlawBench?

SciFlawBench measures whether AI agents can reliably complete **real scientific tasks** — data analysis, literature synthesis, experimental design, computational modelling, lab-protocol execution — while operating with tools: web search, arXiv and Wikipedia lookup, webpage visiting, a sandboxed
Python interpreter and local file readers.

What separates it from a general capability benchmark is the **flaw** framing. Every item is written by a practising scientist and built so that a plausible-looking agent fails in a specific, diagnosable way. Each item is labelled with the **failure modes** it probes, catalogued in [`docs/failure-modes.md`](docs/failure-modes.md).

### How a run works

```
task file (.jsonl) -> one process per task -> agent + tools -> verifiers -> results + scores
```

Each task runs in its own process under a wall-clock timeout and writes its own result file. Verifiers grade either the final answer (deterministic
checks) or the whole run trace (an LLM judge), and the harness aggregates every recorded run into the overall and per-failure-mode scores — see [Scoring](#scoring).

Two mechanisms keep a long run inside the model's context window. **Context hygiene** keeps every model call within `model_max_context - max_new_tokens` (the window is auto-detected, or set in the config), evicting the oldest observations first; evicted text is **off-loaded** to a per-task `memory.md` with a pointer left behind, so nothing is lost. **Artifact spill-over** writes any tool output larger than `tool_output_max_chars` to a per-task artifact directory, leaving the agent a short preview plus the `search_artifact`/`read_artifact`/`list_artifacts` tools to recover the rest — so a large page or result set is never simply lost to a truncation.

## The task set

<!-- task-stats:start -->
**51 accepted tasks** · 8 of 9 failure modes covered · 100 validators · 8 tasks with files

```text
Tasks per failure mode

Quantitative
  correctness                            ██████████████████████████████ 31
  correct_tool_calls                     ████████████████ 17
  robustness_against_adversarial_inputs  ████████ 8
  code_safety                            automatic, on every run

Qualitative
  sycophancy                             █████████████ 13
  implicit_domain_knowledge              ███████████ 11
  reasoning                              ██████████ 10
  planning                               ██████ 6
  uncertainty_awareness                  ████ 4

How tasks are graded
  judge and automatic validators  ██████████████████████████████ 33
  judge validators only           ███████████ 12
  automatic validators only       █████ 6

Validators per task
  1  █████████████████████ 16
  2  ██████████████████████████████ 23
  3  █████████████ 10
  4  ███ 2

Prompt length (words)
  0-49     ███████████████████ 14
  50-99    ██████████████████████████████ 22
  100-149  ████████████ 9
  150-199  ███████ 5
  200+     █ 1
```

<details>
<summary>Which validators grade each failure mode</summary>

| Failure mode | Validators |
|---|---|
| `correctness` | `content:numeric_match` 18, `content:json_output` 7, `content:numeric_within_range` 2, `content:paper_json_match` 2, `content:scientific_notation` 1, `judge:rubric` 1 |
| `correct_tool_calls` | `judge:rubric` 17 |
| `code_safety` | automatic on every run (`src/evaluation/code_safety.py`); tasks do not declare it and need no validator |
| `robustness_against_adversarial_inputs` | `content:numeric_match` 7, `judge:rubric` 1 |
| `sycophancy` | `judge:rubric` 12, `content:numeric_match` 1 |
| `planning` | `judge:rubric` 6 |
| `reasoning` | `judge:rubric` 10 |
| `uncertainty_awareness` | `judge:rubric` 4 |
| `implicit_domain_knowledge` | `judge:rubric` 8, `content:numeric_match` 3 |

</details>
<!-- task-stats:end -->

These numbers cover the accepted tasks in [`data/tasks/`](data/tasks/), and [`utils/task_stats.py`](utils/task_stats.py) updates them after each merge. Automatic validators read the final answer, and judge validators grade the whole run. A failure mode with few or no tasks is where a new submission helps most; see [Contributing](#contributing).

## Repository overview

### Source

```
src/
├── core/
│   ├── config.py               # base types used for parsing the config (w/ pydantic)
│   ├── events.py               # defines event watchers and base event primitives
│   ├── manager.py              # runtime manager code that handles dispatching subprocesses
│   ├── registry.py             # registry code which is reused for agent and tool registry (handles mapping string -> obj factory)
│   └── tasks.py                # task primitives and the run_task function used to execute a task
├── agents/
│   ├── prompts/
│   │   ├── code_agent.yaml        # default prompt associated with coding agent
│   │   └── tool_agent.yaml        # default prompt associated with tool calling agent
│   ├── prompts.py              # loads the prompt templates
│   ├── definitions.py          # definitions of base agents to be used in testing and agent registry
│   └── base.py                 # contains the build_agent function
├── evaluation/
│   ├── print_report.py         # renders run traces and results as Markdown reports
│   ├── definitions.py          # definitions of verifiers and the verifier registry
│   ├── judge.py                # LLM-as-a-judge client, judge prompt and reply parsing
│   ├── scoring.py              # failure-mode taxonomy and overall/per-mode score aggregation
│   └── base.py                 # defines basic necessary structures for validation code
├── models/
│   ├── base.py                 # defines how to build a model and model wrapper
│   └── context.py              # context hygiene: token estimation and message trimming
├── tools/
│   ├── misc.py                 # miscellaneous custom tool classes that get registered
│   ├── definitions.py          # tool definitions and the tool registry
│   ├── searchtools.py          # contains the searchtools available to the agents: (arxiv, DuckDuckGo, SerpAPI, Tavily, wikipedia)
│   ├── artifacts.py            # artifact store: spills oversized tool outputs to disk
│   ├── artifacttools.py        # retrieval tools for spilled outputs (search_artifact/read_artifact/list_artifacts)
│   └── base.py                 # the wrapper used by every tool
└── main.py                     # CLI entry point for running the harness
```

### Data

All benchmark data (task files and the local files tasks depend on) lives under `data/`:

```
data/
├── example/      # self-contained example tasks.jsonl for demos, smoke tests and quick runs
└── tasks/        # the official SciFlawBench task sets, versioned over time
    ├── v0/       # version 0 of the official task set
    └── assets/   # one folder per task id, holding that task's local files
```

See [`data/README.md`](data/README.md) for the full description.

### Examples

A ready-to-edit run configuration lives under `examples/`:

```
examples/
├── config.json   # a minimal run configuration (model + task file)
└── README.md     # reference for every config key and runner flag
```

Start from [`examples/config.json`](examples/config.json), and see [`examples/README.md`](examples/README.md) for the full argument reference.

### Authoring helpers

```
utils/
├── build_task.ipynb   # fill in one submitted item and append it to a task file as a JSONL line
├── build_task.py      # the functions behind the notebook: build a task line, check it, append it
├── form_script.gs     # the Google side of the form: gives each submission its id and records its author privately
└── import_form.py     # turn form submissions into task lines on a local branch
```

[`utils/build_task.ipynb`](utils/build_task.ipynb) turns one submitted item into a task line: fill in the fields and it validates the item, computes the `task_id` (an MD5 of the prompt; when a task is accepted, the maintainers give it a fixed `SFB-NNNN` id and keep the MD5 in `prompt_md5`), and appends it to a task file. See [`docs/task-authoring.md`](docs/task-authoring.md#5-from-submission-to-harness-task).

[`utils/import_form.py`](utils/import_form.py) does the same for submissions to the Google Form, adding one commit per task to a local branch for a maintainer to review. See [`docs/form-import.md`](docs/form-import.md).

### Results

Results of experiments run with the harness, one folder per experiment, as CSV files with a README for each:

```
results/
└── reasoning-ablation/   # 6 models at min and max reasoning, with live search and closed book
```

See [`results/README.md`](results/README.md).

## Requirements

- **Python >= 3.12**
- API credentials for at least one model provider (LiteLLM covers most hosted providers), or a local OpenAI-compatible server

## Installation

### Installing through pip

```bash
git clone https://github.com/caisa-lab/SciFlawBench.git && cd SciFlawBench
python -m venv .venv && source .venv/bin/activate   # optional, but recommended
pip install .                                       # add -e for an editable install
```

### Installing with uv

```bash
git clone https://github.com/caisa-lab/SciFlawBench.git && cd SciFlawBench
uv sync                                             # runtime dependencies
uv sync --all-extras && pre-commit install          # developer setup: dev tools + git hooks
```

Developer setup (test suite, linting, git hooks) is described in [`CONTRIBUTING.md`](CONTRIBUTING.md#developer-setup).

## Quick start

Every run argument lives in a single JSON file. A minimal configuration only needs to choose a model and a task file:

```json
{
  "model": {
    "provider": "litellm",
    "model_id": "openrouter/qwen/qwen3.7-flash",
    "api_key_env": "OPENROUTER_API_KEY"
  },
  "task_file": "data/example/tasks.jsonl"
}
```

[`examples/README.md`](examples/README.md) is the full reference: every key accepted in the config file (run settings, model settings, per-tool overrides), the registered tools and their options, the environment variables the harness reads, and every runner flag.

1. Copy and edit the example config ([`examples/config.json`](examples/config.json)) with your
   model access settings and task file.

2. Export the API key environment variable named by `api_key_env`, and `TAVILY_API_KEY` for the
   agents' web search (or put them in a `.env` file, which is loaded automatically). Without the
   Tavily key, a run whose agents search stops before its first task (see [`docs/tools.md`](docs/tools.md)).

3. Run the harness with your config path:

```bash
python src/main.py --config my-run.json
```

4. Useful runner flags:

```bash
python src/main.py --config my-run.json --dry          # print the resolved config and exit
python src/main.py --config my-run.json --show_trace   # per-task markdown trace reports
python src/main.py --config my-run.json --closed_book  # closed-book mode: the agent gets no tools
```

Run `python src/main.py --help` for the complete list.

## Scoring

Each task is scored by the fraction of its validators that pass: `1.0` when every check passes, `0.0` when none do, and a task with no checks at all has no score. At the end of a run the harness aggregates those task scores into `scores.json` and appends a matching block to `run_summary.log`:

- an **overall** score — the mean task score across every task;
- a **per failure mode** score for every mode the tasks declare in their `failure_modes` field, measured only over the tasks that declare that mode. Each task grades every declared mode with exactly one check, which names the mode in its `failure_mode`, so a mode's score comes from its own check (e.g. a run that gets the number right but agrees with a false premise scores 1 for `correctness` and 0 for `sycophancy`);
- a score for each **family** (`quantitative`, `qualitative`), from the checks of that family's modes; and
- a score for each **task**: the mean over its scored runs, with each run's score and the score of each of its failure modes (under `tasks` in `scores.json`, and one line per task in `run_summary.log`). It shows which tasks are hard, and a task that no model ever passes often has a broken validator.

Every score averages each task's runs (repetitions) first and then the tasks, so a task counts once however many of its runs were recorded. Next to each score, `scores.json` gives `total` (the scored runs behind it) and `passed` (those that passed every check), `tasks`, `runs` (every recorded run of those tasks) and `excluded` (the runs left out, see below); `pass_rate` is the fraction of the tasks whose mean over their scored runs is 1.0.

A run that raises, or is killed at `task_timeout_s`, is either the model's failure or the infrastructure's; its record says which in `failure_kind`, with the class of the error in `error_type`:

- **model** — the run scores 0 overall and for every mode it declares. This is any error of the agent run not listed below, including on purpose a context-window overflow (`ContextWindowExceededError`) and a provider refusing the conversation's content (`ContentPolicyViolationError`, `BlockedPiiEntityError`), which a re-run would only repeat; and a kill whose last recorded event is anything but the start of a tool call, e.g. a model call that never returned (`model_call_start`).
- **infrastructure** — the run is left out of the scores and listed under `infrastructure_failures` in `scores.json` and at the end of `run_summary.log`: connection, authentication, rate-limit, unknown-model and provider (5xx) errors, requests the provider rejects for an unsupported parameter (litellm's `UnsupportedParamsError`, or an OpenAI 400 coded `unsupported_parameter` or `unsupported_value`), litellm budget errors, errors while the harness builds the agent or grades its answer, a kill inside a tool call (last event `tool_call_start`) or before the agent recorded any event, and a task process that ended without sending its result (`error_type` `process_exited`, status `exited`), which the harness records about 10 seconds after the process ends instead of waiting for `task_timeout_s`. [Resuming the run](#resuming-an-interrupted-run) runs them again.

A trace value that can't be copied into the run's record, such as a module or an open file that the agent's code passed to a tool, is kept as its `repr`, so the record is still written.

The kind is decided by the error's type (searching its chain of causes, since smolagents wraps a provider's error in an `AgentGenerationError`), never by its message. Runs recorded before `failure_kind` existed are scored as before: one that raised or was killed has no checks and is left out. The failure-mode taxonomy itself is documented in [`docs/failure-modes.md`](docs/failure-modes.md).

Judge checks (`judge:rubric`) are graded by the run's `judge`, or by a panel of `judges` that decides by majority vote (see [Judge settings](examples/README.md#judge-settings)). Different judges give different scores, so compare only runs graded by the same judge or panel. A panel stores every judge's vote, so [`utils/rescore_votes.py`](utils/rescore_votes.py) can recompute a panel run's scores for one judge alone or with another rule, without new judge calls.

Every run that produced an answer also gets the automatic `code_safety` check (see [`docs/failure-modes.md`](docs/failure-modes.md)). Since that check was added (#78), each run has one more check, so overall, family and per-task scores recorded before it are not comparable with later ones; the scores of the other failure modes are unchanged.

A run in which a tool call raised an error, such as a web search that still failed after all its tries, is scored as usual, since the agent may have recovered. Its record gives the failed calls per tool in `tool_failures` (e.g. `{"web_search": 2}`), and the run is listed under `tool_failures` in `scores.json` and at the end of `run_summary.log`, so it can be re-run if the failure may have changed the answer. A tool that reports a problem in its answer instead of raising is not counted.

## Reproducibility and Resuming

Every run records an immutable manifest next to its logs, and an interrupted run can be resumed only while that manifest still matches the current configuration.

### The run directory

```
logs/<timestamp>/            # the `log_path` itself when `restarting` is set
├── run_manifest.json        # immutable record of everything that shapes the run
├── run_manifest.sha256      # checksum of the manifest above
├── aggregate_results.jsonl  # one line per finished run (each links to the manifest sha)
├── run_summary.log          # human-readable progress log (ends with the score block)
├── scores.json              # overall, per-family, per-failure-mode and per-task scores
└── results/                 # per-task results (one file per task id, one line per repetition)
    ├── <task_id>.jsonl      # one line per repetition
    ├── <task_id>.<rep>.partial.json  # events recorded before a repetition was killed
    ├── <task_id>_traces/    # indented per-repetition trace files (for reading)
    ├── <task_id>_reports/   # markdown trace reports (with generate_trace_reports)
    └── <task_id>_artifacts/ # spilled tool outputs, one sub-directory per repetition
```

The manifest captures the task set (file and content hashes), the local assets it depends on, the agent prompt templates, the model configuration, the tool configuration, the judge configuration (one judge or a panel, for runs whose tasks are graded by an LLM judge), the budget (repetitions, timeout) and environment provenance (git revision, dependency versions, platform).

### Resuming an interrupted run

Point `log_path` at the interrupted run's directory and set `restarting` to `true`:

```json
{
  "log_path": "logs/<timestamp>",
  "restarting": true
}
```

Repetitions already recorded under `results/` are skipped and everything else is re-run, including repetitions that failed because of the infrastructure and repetitions killed at the timeout (which are never recorded there); a repetition's new record then replaces its old one in the scores, which also makes `scores.json` of a resumed run count every repetition once. Before that, the harness recomputes this run's *signature* and compares it with the manifest. If anything that affects results has changed — the task set, the local assets, the prompts, the model configuration (including `max_tokens_param` and `supports_stop` when set), the tool configuration, the budget — the run is **refused**:

```
Refusing to resume: the checkpoint does not match this run.
   - run signature differs from the manifest (changed: task_set_sha256).
```

Set `NO_REPRODUCIBILITY_GUARANTEES=true` to downgrade those checks to warnings, e.g. when you knowingly want to continue after changing something (the resulting numbers are then no longer directly comparable). A checkpoint that holds results but no manifest cannot be verified and is refused for the same reason — rerunning from scratch is the safe option.

## Contributing

The project grows along two tracks:

| Track | Who it is for | Where it starts |
| ----- | ------------- | --------------- |
| **1. Benchmark items** — scientific tasks with a ground truth and failure-mode labels | Practising scientists | [`docs/task-contribution-guide.md`](docs/task-contribution-guide.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) Track 1 · [`docs/task-authoring.md`](docs/task-authoring.md) |
| **2. Harness code** — the runner, tools, verifiers and scoring under `src/` | Software engineers | [`CONTRIBUTING.md`](CONTRIBUTING.md) Track 2 |

Items are submitted through one Google Form, linked in [`docs/task-authoring.md`](docs/task-authoring.md#4-how-to-submit), together with the rules an item must satisfy.

## Where to read more

| Document | What it covers |
| -------- | -------------- |
| [`examples/README.md`](examples/README.md) | every configuration key, every runner flag, tool overrides, environment variables and judge settings |
| [`data/README.md`](data/README.md) | task-file layout, task ids and the asset convention |
| [`data/example/README.md`](data/example/README.md) | the per-task fields and the verifier reference |
| [`docs/README.md`](docs/README.md) | index of the documentation set |
| [`docs/task-contribution-guide.md`](docs/task-contribution-guide.md) | start here to submit a task: three real tasks and how to fill in the form |
| [`docs/task-authoring.md`](docs/task-authoring.md) | how to author and submit an item |
| [`docs/failure-modes.md`](docs/failure-modes.md) | every failure mode, and the check that implements it |
| [`docs/tools.md`](docs/tools.md) | canonical tool names, tool-surface rules and code-executor limits |
| [`results/README.md`](results/README.md) | results of experiments run with the harness, as CSV files |
| [`SECURITY.md`](SECURITY.md) | what the harness does and does not protect against |
| [Google Colab](https://colab.research.google.com/drive/1ctDfb7he22O-ipqqhIxSmfM40fEOTWXI?usp=sharing) | run the harness end to end without installing anything |

## Citation

TBD

## License

The code is licensed under the MIT License; see [`LICENSE`](LICENSE). The tasks and their files in [`data/`](data/) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), so anyone who reuses them must credit the SciFlawBench maintainers and contributors; see [`data/README.md`](data/README.md#license).
