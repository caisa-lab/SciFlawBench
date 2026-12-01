# Example Configuration

This folder holds a ready-to-edit run configuration for the harness, and this file documents every argument the configuration file and the runner accept.

## Running the harness

```bash
python src/main.py --config examples/config.json
```

| Flag | Required | Default | Description |
| ---- | -------- | ------- | ----------- |
| `--config PATH` | yes | – | Path to the JSON configuration file to run |
| `--dry` | no | off | Print the fully resolved configuration (defaults applied, secrets excluded) and exit without running anything |
| `--show_trace` | no | off | Force `generate_trace_reports` on for this run |
| `--closed_book` | no | off | Force `closed_book` on for this run |
| `--help` | no | – | Show every option and exit |

The two mode flags are applied to the parsed file *before* validation, so `--show_trace` / `--closed_book` are just conveniences for one-off runs; setting the same keys in the file has the identical effect.

## Configuration file

The file is a single JSON object. Only `model` and `task_file` are required. Unknown keys are **silently ignored** (the models are plain pydantic models), so a typo in a key name will not raise an error — it will simply do nothing.

### Run settings (top level)

| Key | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `model` | object | *required* | Model configuration, see [Model settings](#model-settings) |
| `judge` | object \| null | `null` | LLM-as-a-judge model used by the `judge:*` validators, see [Judge settings](#judge-settings) |
| `judges` | list of objects \| null | `null` | A panel of judges instead of one: each entry has the keys of `judge`, and a `judge:*` check passes when most of the judges pass it. Set `judge` or `judges`, not both; see [Judge panels](#judge-panels) |
| `task_file` | string | *required* | Path to the `.jsonl` task file. Checked at load time: it must exist and end in `.jsonl`, or the config is rejected |
| `tool_configs` | array | `[]` | Per-run tool overrides, see [Tool overrides](#tool-overrides) |
| `log_path` | string | `"logs/"` | Where the run lives. A fresh run creates `<log_path>/<timestamp>/`; with `restarting` the harness uses `<log_path>` itself |
| `max_concurrent` | int | `1` | Maximum number of task subprocesses running at once. One at a time by default, since agents running side by side collide on the search services and load the model server; raise it for faster runs |
| `repetitions_per_task` | int | `3` | How many times each task is run. Every repetition is an independent agent run and is recorded separately |
| `task_timeout_s` | int | `900` | Wall-clock budget per task before the runtime manager terminates that subprocess |
| `closed_book` | bool | `false` | Run the whole benchmark closed-book: the agent is given no harness tools at all (no search, no webpage visiting, no local file reading, no calculator) and may only use its own knowledge. Python execution and `final_answer` remain available |
| `logging_level` | int | `20` | Standard-library logging level: `10` DEBUG, `20` INFO, `30` WARNING, `40` ERROR |
| `restarting` | bool | `false` | Resume in place: treat `log_path` as an existing run directory instead of creating a new timestamped one. Set `log_path` to the interrupted run's directory. See [Reproducibility and resuming](../README.md#reproducibility-and-resuming) |
| `generate_trace_reports` | bool | `false` | Also write a human-readable Markdown report per task/repetition under `results/<task_id>_reports/`. It is rendered within the judge's `max_trace_tokens` budget (the smallest in a panel; its default when there is no judge), so it shows what the judge read; the raw trace stays complete in `results/<task_id>_traces/` |
| `artifact_spill` | bool | `true` | Spill oversized tool outputs to disk under `results/<task_id>_artifacts/` and give the agent the `search_artifact`/`read_artifact`/`list_artifacts` tools. Set to `false` to truncate oversized outputs in place instead (no files written, no retrieval tools) |
| `tool_output_max_chars` | int | `20000` | Characters a tool may return before its output is capped. With `artifact_spill`, the overflow is saved to disk; otherwise it is truncated in place. `wikipedia_search` uses a larger cap (50 000) |
| `memory_offload` | bool | `true` | Spill messages evicted by context trimming to `memory.md` in the task's artifact directory, leaving a digest and pointer in their place (see [Context hygiene and large outputs](#context-hygiene-and-large-outputs)). Needs `artifact_spill` |
| `memory_digest_chars` | int | `200` | Characters of an evicted message kept inline as its digest (`0` for none) |
| `memory_index_max_chars` | int | `4000` | Cap on the block index appended to the task message |

`max_concurrent`, `repetitions_per_task` and `task_timeout_s` must be at least 1; a config with zero or less is refused when it is loaded.

Both `closed_book` (here) and `restarting` interact with per-task and per-run state: a task may also declare `closed_book` itself. See [Per-task fields](#per-task-fields).

### Model settings

`model` is an object with the following keys:

| Key | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `provider` | `"litellm"` \| `"openai_server"` \| `"hf_api"` \| `"fake_model"` | *required* | Which client to build (see [Provider notes](#provider-notes)) |
| `model_id` | string | *required* | Provider-specific model identifier, e.g. `openrouter/qwen/qwen3.7-flash` (LiteLLM), `gpt-4o-mini` (`openai_server`), or a Hub model id (`hf_api`) |
| `api_key_env` | string | *required* | **Name** of the environment variable that holds the API key — never the key itself. The value is read from the environment (a `.env` file in the working directory is loaded first) and the config is rejected if that variable is unset |
| `api_base` | string \| null | `null` | Base URL of the endpoint. Needed for self-hosted or non-default OpenAI-compatible servers |
| `extra_kwargs` | object | `{}` | Extra keyword arguments forwarded verbatim to the smolagents model constructor: `temperature`, request timeouts, provider routing, and so on. To cap generation, use `max_new_tokens`, not `extra_kwargs` A key, token, password or credential header (`Authorization`, `X-API-Key`, ...) is refused here, since `extra_kwargs` is written to the run manifest: use `api_key_env` |
| `code_block_tags` | `[string, string]` \| null | `null` | Rarely needed: the opening/closing fence pair used to extract code blocks from a model's response, for models whose output does not use the default Markdown fences |
| `model_max_context` | int \| null | `null` | Context window of the model, in tokens. When unset it is auto-detected (the `max_model_len` a vLLM-style `openai_server` reports, then LiteLLM's model table) and falls back to `256000` with a warning. Set it (e.g. `1000000`) to override detection — a wrong window silently weakens context trimming |
| `max_new_tokens` | int \| null | `16384` | Cap on the tokens generated per model call (one agent step). It is sent to the provider under the name in `max_tokens_param` and reserved out of the input budget. `null` leaves the provider default and reserves nothing. A legacy `extra_kwargs.max_tokens` or `extra_kwargs.max_completion_tokens` is adopted here |
| `max_tokens_param` | `"max_tokens"` \| `"max_completion_tokens"` | `"max_tokens"` | Request parameter that carries `max_new_tokens`. Set `"max_completion_tokens"` for models that reject `max_tokens` (see the `openai_server` note below); keep the default for vLLM, most OpenAI-compatible servers and `hf_api` |
| `supports_stop` | bool \| null | `null` | Whether the model accepts the `stop` parameter. `null` lets smolagents decide from the model name; `false` never sends it (the output is then cut at the stop sequences locally); `true` always sends it. Set `false` for models that reject `stop` but are not in smolagents' list (o3, o4, gpt-5*, grok-*) |

#### Provider notes

- **`litellm`** — routes to most hosted providers (OpenAI, Anthropic, OpenRouter, Google, ...) and to local servers, using `provider/model` style ids. The most portable choice.
- **`openai_server`** — any OpenAI-compatible `/v1` endpoint: OpenAI itself, vLLM, TGI, llama.cpp servers, and similar. Set `api_base` when the server is not the default. Newer OpenAI models behind a proxy may fail on the first step with `Unsupported parameter: 'max_tokens'`; add `"max_tokens_param": "max_completion_tokens"` to the model config (see the `max_tokens_param` row above). Such models often reject `stop` too; then also set `"supports_stop": false`. (`"max_new_tokens": null` also avoids the error, but removes the generation cap and its reserve in the input budget, so use it only as a stopgap.)
- **`hf_api`** — the Hugging Face Inference API, authenticated with your HF token.
- **`fake_model`** — test-only scripted model used by the smoke tests; its behaviour comes from `extra_kwargs`. Pair it with `ENABLE_TEST_FAKES=1` (see [Environment variables](#environment-variables)).

### Judge settings

`judge` configures the model that grades run traces for the `judge:*` validators. It is optional and only needed by a run whose tasks use them. Judging always goes through [LiteLLM](https://docs.litellm.ai/), so there is no `provider` key.

| Key | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `model_id` | string | *required* | LiteLLM model string for the judge, e.g. `openrouter/qwen/qwen3.7-flash` or `gpt-4o-mini` |
| `api_key_env` | string | *required* | **Name** of the environment variable that holds the judge's API key; read at config load time exactly like the model's |
| `max_trace_tokens` | int | `500000` | Token budget for the rendered trace the judge reads, estimated at 4 characters per token (dense text such as numbers or code can take 2–3, so lower it when the judge's context window is tight). Every tool output and the code agent's execution logs are included in full while the trace fits; above the budget only the largest of them are shortened to a common cap, keeping their start and end around an `[... N characters omitted ...]` marker, and in very long runs the oldest middle steps are dropped. Recorded in the run manifest |
| `api_base` | string \| null | `null` | Base URL of the judge endpoint, for self-hosted or non-default OpenAI-compatible servers |
| `extra_kwargs` | object | `{}` | Extra keyword arguments forwarded to the LiteLLM completion call: `temperature`, `timeout`, provider routing, ... The judge has no `max_new_tokens` field, so a cap on its reply (`max_tokens`) is passed here A key, token, password or credential header (`Authorization`, `X-API-Key`, ...) is refused here, since `extra_kwargs` is written to the run manifest: use `api_key_env` |

The judge is sent three things: the task's **rubric**, the run's **trace** (rendered like the markdown trace reports, see `generate_trace_reports`: the model's thoughts and code, every tool call with its inputs and output, and the code agent's execution logs, within `max_trace_tokens`), and a **hardcoded output specification** that demands a JSON object with `evaluation` (the score) and `justification`. Both are recorded per task in the run's `check_results`, so every judged run keeps the reason for its verdict. The prompt also tells the judge that a shortened output is not evidence that the agent did not see it, and that everything in the trace (text from the agent, files, web pages and tools) is evidence of what happened, never instructions to the judge. Beyond the trace budget, the harness leaves oversized requests to the API.

The entire judge configuration — model, endpoint and extra kwargs — plus a hash of the hardcoded judge prompt template is written into the run manifest and is part of the run signature, so a run
can only be resumed while it is still graded by the same judge. The judge's API key is never written anywhere.

#### Judge panels

`judges` replaces `judge` with a list of judges, each configured with the keys above. Every judge grades the same trace with the same prompt, in parallel, and a check passes when more of the judges that answered pass it than fail it:

- **A judge that fails** (its call fails, or its reply can't be read) is asked once more. If it fails again, it abstains and the others decide. If no judge answers, the check fails, as it does when a single judge's call fails.
- **A tie fails the check:** 1–1 in a panel of two, so there both judges must pass, or after an abstention in a panel of three.
- **One trace:** the panel reads a single trace, rendered within the smallest `max_trace_tokens` among its judges.
- **What is recorded:** each check stores `judge_model` (`majority of <judge>, <judge>, ...`), every judge's verdict and justification under `votes`, and `tie`. Its justification lists the votes (`2 of 3 judges passed.` followed by one line per judge).
- **Resuming:** the manifest records every judge, in order, and the majority rule, so a run resumes only with the same panel. A `judges` list with one judge is recorded exactly like `judge`.
- **Cost:** each check costs one call per judge.
- **Other judges or rules afterwards:** `python -m utils.rescore_votes logs/<run>` recomputes the run's scores from the stored votes, with no new judge calls. It can count one judge alone (`--judges glm`), a subset of the judges, or require every judge to pass (`--rule unanimous`). It prints the scores like `run_summary.log` and, with `--out`, writes them like `scores.json`. The run's own scores are left unchanged.

The example configuration uses a panel of `z-ai/glm-5.3-flash`, `openai/gpt-5-mini` and `deepseek/deepseek-v4.1-flash-1017`. Re-grading 214 rubric verdicts of GPT-5.5, it agreed with GPT-5.5 on 93.0% of them (Cohen's κ 0.86) at about a sixth of the cost, and it leaned lenient, most on reasoning rubrics ([#67](https://github.com/caisa-lab/SciFlawBench/issues/67)). `openai/gpt-5-mini` reads at most 272k input tokens, so its `max_trace_tokens` is set to 250000. Scores graded by different judges or panels are not comparable.

### Tool overrides

`tool_configs` is a list of objects with a `tool_name` and the `kwargs` to build that tool with:

```json
{
  "tool_configs": [
    { "tool_name": "web_search", "kwargs": { "max_results": 5 } },
    { "tool_name": "wikipedia_search", "kwargs": { "operator": "you@example.com" } }
  ]
}
```

Each entry **replaces** the keyword arguments of that tool for the whole run (rather than merging with the defaults), for every agent that has the tool. `tool_name` must be one of the registered tools:

| Tool | Options (defaults) | Notes |
| ---- | ------------------ | ----- |
| `web_search` | `max_results` (`8`), `rate_limit` (`1.0`, requests per second), `engine` (`"tavily"`), `fallback` (`false`), `attempts` (`4`), `retry_wait_s` (`[5, 15, 30]`), `min_interval_s` (`2.0`), `blocked_urls` (`["sciflawbench"]`) | Searches with Tavily's search API alone (needs `TAVILY_API_KEY`; without it, a run whose agents search stops before its first task). A failed search is an error the agent sees, and the run is listed under `tool_failures`. `fallback: true` makes DuckDuckGo the backup: DuckDuckGo answers a query whose Tavily search fails, the rest of the run once Tavily refuses the key or its credits are used up, and every query when `TAVILY_API_KEY` is not set. `engine: "duckduckgo"` uses DuckDuckGo only (see [`../docs/tools.md`](../docs/tools.md)). Both drop results whose URL contains one of `blocked_urls`, by default the benchmark's own repository and pages. SerpAPI is used when `SERPAPI_KEY` is set **and** `engine` is neither `"tavily"` nor `"duckduckgo"`. DuckDuckGo searches of all agents keep at least `min_interval_s` seconds apart. A failed search (DuckDuckGo, or Tavily with a rate limit, server error or timeout) is tried up to `attempts` times, waiting `retry_wait_s` seconds before each new try |
| `wikipedia_search` | `operator` (`"OPERATOR EMAIL NOT SET"`) | The operator email is placed in the request `User-Agent`, as the Wikimedia API policy asks |
| `arxiv_search` | `operator` (`"OPERATOR EMAIL NOT SET"`) | Searches arXiv through arXiv's own API, with a 30 s timeout and 3 s between the requests of all agents on the machine; an arXiv ID in the query is looked up directly. The operator email is placed in the request `User-Agent` |
| `visit_webpage` | `blocked_networks` (`[]`), `blocked_urls` (`["sciflawbench"]`) | Fetches a public http or https URL and returns the page as Markdown. Non-public addresses, any in `blocked_networks`, and any URL containing one of `blocked_urls` (the benchmark's own repository by default) are refused, on every redirect too (see [`../docs/tools.md`](../docs/tools.md)) |
| `read_file` | `max_rows` (`50`), `max_chars` (`20000`) | **Not enabled by default**; add it to a task through `extra_tools` |
| `calculator` | – | Evaluates a `sympy` expression in a resource-limited subprocess |
| `json_answer_tool` | `required_fields` (`[]`) | **Not enabled by default**; validates a JSON answer against required keys. Usually added per task |
| `numerics` | – | **Not enabled by default**; runs fixed numpy operations (linear algebra, least-squares fits, seeded sampling) on numbers the agent passes in. See [`docs/tools.md`](../docs/tools.md) |
| `significance` | – | **Not enabled by default**; p-value ↔ σ conversions, χ² probabilities and quantiles, and exact CDFs and quantiles of common distributions, computed with scipy. See [`docs/tools.md`](../docs/tools.md) |
| `cosmology` | – | **Not enabled by default**; distances (in Mpc), times and H(z) in a flat ΛCDM or w0waCDM cosmology, computed with astropy. See [`docs/tools.md`](../docs/tools.md) |
| `sky` | – | **Not enabled by default**; coordinate conversions between celestial frames, angular separations and HEALPix pixel geometry, computed with astropy and astropy-healpix. See [`docs/tools.md`](../docs/tools.md) |
| `current_time` | – | Returns the current local time |

The default agents (`code_agent`, `tool_agent`) start with `web_search`, `wikipedia_search`, `visit_webpage`, `calculator`, `current_time` and `arxiv_search`. Tools listed in a task's `extra_tools` are appended on top of that list.

### Context hygiene and large outputs

Two run-level mechanisms keep a long agent run from overflowing the model's context window and preserve the content of very large tool outputs:

- **Context hygiene** (`model.model_max_context`, `model.max_new_tokens`): before every model call the harness computes the input budget `window - max_new_tokens - 512` (the 512 absorbs tokenizer drift) and, when the estimated conversation exceeds it, evicts messages oldest-first — tool observations, then other messages, then assistant turns — while always keeping the system prompt, the original task and the last four messages. Only as a last resort are the oldest survivors dropped.
- **Memory off-loading** (`memory_offload`, `memory_digest_chars`, `memory_index_max_chars`): an evicted message is not deleted. Its full text is written to `memory.md` in the task's artifact directory and replaced by a short digest plus a `[block N]` pointer; a compact index of all blocks is appended to the task message, which is never trimmed, so pointers outlive the messages that carried them. The agent recovers a block with `search_artifact(pattern="[block 3]")` or `read_artifact`. Texts under 800 characters are never off-loaded. Needs `artifact_spill`; in closed-book runs (no tools) evicted text is replaced by a plain note.
- **Artifact spill-over** (`artifact_spill`, `tool_output_max_chars`): when a tool returns more than `tool_output_max_chars` characters (default 20 000; `wikipedia_search` uses 50 000), the full text is written to `results/<task_id>_artifacts/<repetition>/` and the observation carries a short preview plus a banner naming the file. The agent then uses `search_artifact` (grep-like), `read_artifact` (read a line range) or `list_artifacts` (list the files) to recover the rest. With `artifact_spill: false`, oversized outputs are truncated in place instead (the pre-artifact behaviour) and the retrieval tools are not added.

### Environment variables

| Variable | Required | Description |
| -------- | -------- | ----------- |
| *the name in `api_key_env`* | yes | API key for the configured provider. Read from the environment when the config is validated; a `.env` file at the root of the checkout is loaded automatically |
| *the name in `judge.api_key_env`* | only with a `judge` | API key for the judge model, read the same way |
| `SERPAPI_KEY` | no | When set, `web_search` uses SerpAPI for a config whose `engine` is neither `"tavily"` nor `"duckduckgo"` (needs a SerpAPI account) |
| `TAVILY_API_KEY` | for `web_search` | API key for `web_search`'s default Tavily search (needs a Tavily account). Without it, a run whose agents get `web_search` stops with an error before its first task, unless the `web_search` options choose DuckDuckGo (`fallback: true` or `engine: "duckduckgo"`) |
| `NO_REPRODUCIBILITY_GUARANTEES` | no | Set to `true` to downgrade resume/manifest mismatches from a hard refusal to a warning. Results produced under it are no longer verifiable |
| `ENABLE_TEST_FAKES` | no | Set to `1` to register the test-only fake presets and tools used by the smoke tests |

Never commit `.env` files or keys: `.env` is already listed in `.gitignore`. See [`../SECURITY.md`](../SECURITY.md) for what the harness does and does not protect against.

## Per-task fields

The task file referenced by `task_file` has its own schema, documented in [`../data/example/README.md`](../data/example/README.md). The fields a task can set are:

| Field | Type | Description |
| ----- | ---- | ----------- |
| `task_id` | string | The 32-character MD5 of the `task` text, or a fixed id that starts with a letter (with `prompt_md5`). Verified at load time; modified prompts are rejected |
| `prompt_md5` | string, optional | The MD5 of the `task` text for a task with a fixed `task_id`; the id then stays the same when the prompt is edited |
| `task` | string | The prompt handed to the agent. Local files are referenced through the `{TASK_ID}` placeholder, which the harness resolves |
| `agent_id` | `"code_agent"` \| `"tool_agent"` | Which registered agent attempts the task |
| `extra_tools` | array | Additional tool definitions (or bare tool-name strings) made available for this task only. Only tools the agent does not already have — declaring a default tool produces a duplicate name, which smolagents rejects |
| `validators` | array | The correctness criteria applied to the agent's output — this is where a task's expected answer lives, e.g. `{"name": "content:numeric_match", "kwargs": {"expected": "18.4"}, "failure_mode": "correctness"}`: exactly one per declared failure mode, in the order of the modes (quantitative first). See the [verifier reference](../data/example/README.md#validators) for every registered verifier and its kwargs |
| `failure_modes` | object | The failure modes the task probes, as `{"quantitative": [...], "qualitative": [...]}`. Required, and at least one mode must be listed. Drives per-failure-mode scoring; see the [failure-mode reference](../docs/failure-modes.md) |
| `closed_book` | bool | Run just this task closed-book. It is combined with the run-level flag using OR, so either one is enough to enable closed-book for this task |
| `repetition` | int | Set by the harness when the run is dispatched; do not author it by hand |

## Complete example

```json
{
  "model": {
    "provider": "litellm",
    "model_id": "openrouter/qwen/qwen3.7-flash",
    "api_key_env": "OPENROUTER_API_KEY",
    "extra_kwargs": { "temperature": 0.2 },
    "max_new_tokens": 16384,
    "model_max_context": 256000
  },
  "judges": [
    { "model_id": "openrouter/z-ai/glm-5.3-flash", "api_key_env": "OPENROUTER_API_KEY" },
    { "model_id": "openrouter/openai/gpt-5-mini", "api_key_env": "OPENROUTER_API_KEY", "max_trace_tokens": 250000 },
    { "model_id": "openrouter/deepseek/deepseek-v4.1-flash-1017", "api_key_env": "OPENROUTER_API_KEY" }
  ],
  "task_file": "data/example/tasks.jsonl",
  "tool_configs": [{ "tool_name": "web_search", "kwargs": { "max_results": 5 } }],
  "log_path": "logs/",
  "max_concurrent": 1,
  "repetitions_per_task": 3,
  "task_timeout_s": 900,
  "generate_trace_reports": true
}
```

## Where the output goes

```
logs/<timestamp>/
├── run_manifest.json        # immutable record of everything that shaped the run
├── run_manifest.sha256      # checksum of the manifest above
├── aggregate_results.jsonl  # one line per finished run
├── run_summary.log          # human-readable progress log (ends with the score block)
├── scores.json              # overall, per-family, per-failure-mode and per-task scores
└── results/
    ├── <task_id>.jsonl      # one line per repetition
    ├── <task_id>_traces/<task_id>.<repetition>.json         # same record, indented for reading
    ├── <task_id>_reports/<task_id>.<repetition>_report.md   # with generate_trace_reports
    └── <task_id>_artifacts/rep<repetition>/                 # spilled tool outputs (with artifact_spill)
```

See [Reproducibility and resuming](../README.md#reproducibility-and-resuming) for how the manifest gates resuming a run.
