# SciFlawBench Tools and Scope Reference

This is the canonical list of tools an item may use, how the harness builds an agent's tool surface, and what the sandboxed code executor can and cannot do. It complements [`task-authoring.md`](task-authoring.md) (item authoring) and
[`failure-modes.md`](failure-modes.md) (what items probe).

The single source of truth for what exists is the tool registry in [`../src/tools/definitions.py`](../src/tools/definitions.py); this document is kept in sync with it.

## 1. Canonical tool names

A task submitted through the form gets the default tools below, plus `read_file` when files are uploaded; to use another tool from this table, ask for it in a source note. Every tool named in a task line must match a name from this table. Do not invent ad hoc names — if you need a tool that is missing, ask the organizers to add it (see [section 5](#5-tools-requested-but-not-implemented-yet)).

| Tool | Options (defaults) | Default tool? | Notes |
| ---- | ------------------ | ------------- | ----- |
| `web_search` | `max_results` (`8`), `rate_limit` (`1.0`, requests/second), `engine` (`"tavily"`), `fallback` (`false`), `attempts` (`4`), `retry_wait_s` (`[5, 15, 30]`), `min_interval_s` (`2.0`), `blocked_urls` (`["sciflawbench"]`) | yes | By default the search goes to Tavily's search API alone (`TAVILY_API_KEY`). Without the key, a run whose agents get `web_search` stops with an error before its first task. A search that still fails after its tries, or that Tavily refuses (a bad key, used-up credits), returns the error to the agent; the run goes on and is listed under `tool_failures` in `scores.json` and at the end of `run_summary.log`, so the tasks it affected can be re-run. With `fallback: true` DuckDuckGo is Tavily's backup: a query whose Tavily search still fails after its tries is answered by DuckDuckGo, and the results say so in their first line; once Tavily refuses the key or its credits are used up (HTTP 401, 403, 432 or 433), DuckDuckGo answers the rest of the run; and without `TAVILY_API_KEY` every query goes to DuckDuckGo, with a warning. `engine: "duckduckgo"` uses DuckDuckGo only. The search a run uses is recorded in its manifest (`web_search`) and, unless it is DuckDuckGo alone, in its run signature, so a run resumes only with the same search: a run started while DuckDuckGo was the default backup resumes only with `fallback: true`. Each Tavily search is a basic one (1 Tavily credit) and returns only the ranked pages, in the same format as DuckDuckGo, without Tavily's model-written answer. Both searches drop results whose URL contains one of `blocked_urls` (case-insensitive): by default any URL with "sciflawbench" in it, since the benchmark's own repository, pages and copies hold the tasks and their answers. Tavily's rate limits, server errors and timeouts are tried again like a failed DuckDuckGo search (`attempts`, `retry_wait_s`); a search Tavily refuses fails at once. SerpAPI is used when `SERPAPI_KEY` is set **and** `engine` is neither `"tavily"` nor `"duckduckgo"`. The DuckDuckGo search scrapes search engines that often block it, more so when several agents search at once. So all agents on the machine keep one pace, at least `min_interval_s` seconds between searches (through a lock file in the temp folder), and a failed search is tried up to `attempts` times, waiting `retry_wait_s` seconds before each new try (one number, or a list of growing waits), before the agent sees the error. `min_interval_s` applies to DuckDuckGo only |
| `wikipedia_search` | `operator` (`"OPERATOR EMAIL NOT SET"`) | yes | The operator email is sent in the request `User-Agent`, as the Wikimedia API policy asks. The query is matched against article *titles*; a partial or slightly misspelled title is **auto-resolved** to the closest matching article |
| `arxiv_search` | `operator` (`"OPERATOR EMAIL NOT SET"`) | yes | Searches arXiv through [arXiv's own API](https://info.arxiv.org/help/api/user-manual.html); the operator email goes in the request `User-Agent`. An arXiv ID in the query is looked up directly; otherwise it returns the papers matching all the words (in the asked order, from `fromYear` on), or, if none do, any of them by relevance. Returns up to five papers with ids, titles, abstracts and arXiv links. Keeps 3 s between the requests of all agents on the machine (through a lock file in the temp folder), as arXiv asks, and tries a request again (up to 3 times, 5 s apart) when arXiv is busy, refuses it or does not answer within the 30 s timeout |
| `visit_webpage` | `blocked_networks` (`[]`, CIDR ranges), `blocked_urls` (`["sciflawbench"]`) | yes | Fetches a public http or https URL (20 s timeout) and returns the page as Markdown. The host, and the host of every redirect (followed by hand, at most 5), must resolve only to public addresses outside `blocked_networks`: loopback, private, link-local (such as cloud metadata at `169.254.169.254`) and other non-public addresses are refused with an error message, so a task or an injected instruction can't make the agent read internal services. A URL containing one of `blocked_urls` (case-insensitive, also after decoding %-escapes) is refused before any request, and so is a redirect to one: by default any URL with "sciflawbench" in it, as for the Tavily search, since the benchmark's public repository holds the tasks and their answers. The error message does not say why. At most the first 10 MB of a page are read, with a note at the top when the rest is left out. Its internal 40 000-character limit is disabled so the artifact output cap governs and an oversized page is spilled rather than lost |
| `calculator` | – | yes | Evaluates a `sympy` expression in a subprocess limited to 5 CPU-seconds, 1 GiB and a 10 s wall clock; rejects expressions longer than 500 characters |
| `current_time` | – | yes | Returns the current local time |
| `numerics` | – | **no** — opt-in | Runs a fixed numpy operation on numbers the agent passes in: `solve`, `inverse`, `symmetric_eigenvalues`, `least_squares_fit` (with optional `sigma` or full `covariance`) and `sample_summary` (seeded draws from normal, uniform, lognormal, log-uniform, exponential or Poisson distributions, returned as summary statistics). Inputs are numbers and nested lists only (no code, files or expressions); matrices up to 500×500 (inverse 30×30), up to 10⁶ values or samples, at most 1,000 numbers per returned list |
| `significance` | – | **no** — opt-in | Statistical significance and distribution functions computed with scipy: `p_to_sigma` and `sigma_to_p` (one- or two-sided; `sided` must be given), `chi2_probability` (p-value, two-sided Gaussian-equivalent sigma and χ² per degree of freedom), `chi2_quantile`, and exact `cdf` / `quantile` of the normal, lognormal, uniform, log-uniform, exponential, Poisson, χ² and Student-t distributions. Inputs are numbers, lists of numbers and names from fixed lists (no code, files or expressions); at most 1,000 values per call; Poisson quantiles need probabilities above 0. scipy is imported only when the tool is first used, so runs without it do not pay scipy's import time |
| `cosmology` | – | **no** — opt-in | Distances, times and expansion rate computed with astropy for a flat ΛCDM or flat w0waCDM cosmology (`H0`, `Om0`, optional `w0`, `wa` and `Tcmb0`; `w0 + wa` must not be above 0; `Tcmb0` defaults to 0, i.e. no radiation, and above 0 adds photons and massless neutrinos with astropy's default Neff = 3.04): `distances` (comoving, angular-diameter and luminosity distance in Mpc, not Mpc/h, plus `h`), `times` (lookback time and age in Gyr) and `hubble` (H(z) and E(z)), for up to 1,000 redshifts from 0 to 1,500. Inputs are numbers only; astropy's internet access is switched off and nothing is written to disk. astropy is imported only when the tool is first used, so runs without it do not pay astropy's import time |
| `sky` | – | **no** — opt-in | Sky coordinates and HEALPix pixel geometry computed with astropy and astropy-healpix: `convert` between the `icrs`, `fk5` (J2000), `galactic`, `supergalactic` and `ecliptic` (mean ecliptic, J2000) frames, `separation`, and for HEALPix (`nside` a power of 2 up to 8192, `order` `"ring"` or `"nested"`, no default) `healpix_info`, `healpix_pixels`, `healpix_centers` and `healpix_disc` (pixel count, and indices for discs of at most 1,000 pixels; discs of more than 50,000 pixels are refused, because the search time grows with the square of the pixel count). Angles in degrees; up to 1,000 positions per call. Maps, power spectra and frames that need downloaded data (alt/az, apparent places) are not offered; astropy's internet access and automatic Earth-orientation downloads are switched off. astropy and astropy-healpix are imported only when the tool is first used, so runs without it do not pay their import time |
| `read_file` | `max_rows` (`50`), `max_chars` (`20000`) | **no** — opt-in | Renders CSV/TSV/PSV as tables, pretty-prints JSON, summarises JSONL, lists directories, and returns other text files as-is. Refuses binaries and files over 8 MB |
| `json_answer_tool` | `required_fields` (`[]`) | **no** — opt-in | Validates that a proposed final answer is JSON containing the required keys. It does **not** submit the answer: the agent still has to call `final_answer` |
| `search_artifact` | `pattern`, `path`, `regex`, `ignore_case`, `context_lines`, `max_matches` | **harness-provided** | grep-like search inside a spilled tool output (or across all of the current task's outputs). Added automatically when `artifact_spill` is on |
| `read_artifact` | `path`, `start_line`, `end_line`, `max_chars` | **harness-provided** | Reads a 1-based, inclusive line range of a spilled tool output |
| `list_artifacts` | – | **harness-provided** | Lists the spilled tool outputs saved for the current task |

**The `*_artifact` tools are harness-provided, not registered.** They are *not* entries in the tool registry, so a task must not list them in its `extra_tools` — doing so fails with an unknown-tool error. (A `tool_configs` entry naming one is a harmless no-op: that map only overrides tools the agent already has.) Instead, `build_agent` constructs and appends them itself whenever artifact spill-over is on (the default `artifact_spill: true`). From the model's point of view they are ordinary tools: a `code_agent` sees them rendered in its system prompt alongside the built-ins, and a `tool_agent` receives them as callable tool schemas.

The default agents (`code_agent` for code-generating agents, `tool_agent` for tool-calling agents) start with `web_search`, `wikipedia_search`, `visit_webpage`, `calculator`, `current_time` and `arxiv_search`. `final_answer` is supplied by the framework and is always available. When artifact spill-over is enabled the harness also appends `search_artifact`, `read_artifact` and `list_artifacts`.

## 2. Declaring tools on an item

In the harness, the tools a task's agent gets are:

* the agent's **default** tool set (from the chosen `agent_id`), plus
* anything listed in the task's **`extra_tools`**.

```json
{
  "agent_id": "code_agent",
  "extra_tools": [
    { "tool_name": "read_file" },
    { "tool_name": "json_answer_tool", "kwargs": { "required_fields": ["papers"] } }
  ]
}
```

Rules to remember:

* **Only list tools the agent does not already have.** `extra_tools` is *appended* to the defaults, and smolagents rejects duplicate tool names (`ValueError: ... should have a unique name!`), so listing `web_search` on a `code_agent` task fails the run rather than being a harmless no-op.
* `extra_tools` entries may be bare strings (`"read_file"`) or objects with `kwargs`.
* An item that must read a supplied file needs `read_file`: the code executor cannot open files by itself (see [section 4](#4-what-the-code-executor-can-do)).
* A run-wide override of a tool's options is configured in the run config's `tool_configs` (see [`../examples/README.md`](../examples/README.md#tool-overrides)), not per item.

### "Must use tool X"

A submission can require a particular tool call, but the harness has no deterministic tool-call verifier yet: the check is a `judge:rubric` validator whose rubric names the required call and its parameters, applied to the run's trace (which contains every tool name, input and output; very long outputs are shortened to fit the judge's `max_trace_tokens`). If your item needs a hard, mechanical assertion on the invocation log, say so in the issue tracker.

## 3. Tool versioning rules

* If an item depends on a specific tool or package version (e.g. `blastp`, `rdkit==2023.09`), state the version in a source note.
* Items requiring Python 2.7 or other unmaintained/end-of-life packages are not accepted.
* Where a tool has multiple major versions with different behaviour (e.g. different default coordinate epochs), state which version the ground truth assumes.

## 4. What the code executor can do

`code_agent` runs the Python it writes inside smolagents' local executor. That executor is a *containment* for the tool surface, not a security sandbox, and it is deliberately narrow:

* **Imports are restricted** to a small allowlist of standard-library modules: `collections`, `datetime`, `itertools`, `json`, `math`, `queue`, `random`, `re`, `stat`, `statistics`, `time`, `unicodedata`. `json` is there so the agent can read the JSON that tools such as `numerics` return; it cannot reach files, because `open()` is blocked.
* `open()`, `eval`-style builtins and shell access are **not** available.
* Consequently `numpy`, `scipy`, `pandas`, `matplotlib`, `astropy`, `rdkit`, `Bio`/`BioPython` and friends **cannot be imported today** (the opt-in `numerics`, `significance`, `cosmology` and `sky` tools run fixed numpy, scipy and astropy operations instead).

Practical consequences for item design:

* An item that needs to read a supplied file must include the `read_file` tool, and should be written so the arithmetic is doable with the standard-library modules above (or a tool).
* An item whose ground truth depends on a domain library is **not runnable yet**, even if the tool is listed in this document's future-work section. Note the dependency in your submission so the organizers can prioritise it.
* Items whose deliverable is a rendered figure cannot be visually graded by the harness today; phrase the rubric around the computation, the values and the text of the trace.

## 5. Tools requested but not implemented yet

These names appear in contributor material and in annotations, but are **not** registered in the harness. Listing them in an item will make the run fail with an unknown-tool error. Ask the organizers to add them (or pin an equivalent implemented tool) before submitting.

| Requested name | Status | Workaround today |
| -------------- | ------ | ---------------- |
| `python_execution` | Not a tool: it is the agent's built-in capability | Nothing to declare — code execution is always available to `code_agent` |
| `astropy`, `matplotlib`, `numpy`, `pandas`, `scipy` | Not importable (executor allowlist) | Re-express the computation with standard-library modules, use the `numerics` tool for its numpy operations, the `significance` tool for scipy's statistical functions or the `cosmology` tool for astropy's cosmological distances and times, or the `sky` tool for coordinate conversions and HEALPix geometry, or request a dedicated tool |
| `astroquery_simbad` | Not implemented | `visit_webpage` against the SIMBAD web form / `web_search` |
| `blast`, `primer3`, `rdkit`, `BLAST+`, `ASE`, `PyMOL`, `scikit-bio`, `LAMMPS` | Not implemented | None — request them |
| `wget`, `curl` | Not implemented | `visit_webpage` for pages; ask for a fetch-to-disk tool if an item needs files on disk |

## 6. Domain and scope

| Domain / Subfield | Example topics |
| ----------------- | -------------- |
| Physics | data analysis, simulation, experimental design, lab-protocol execution, literature synthesis |
| General scientific literature synthesis | multi-paper claim reconciliation, meta-analysis, citation verification |

**Out of scope:** pure trivia recall with no reasoning or tool use (e.g. "What year was X discovered?"), non-scientific general coding tasks, purely subjective or ethical debates with no verifiable answer, and tasks requiring proprietary or paywalled data that a reviewer cannot access.

Contributors in the computational sciences regularly reach for domain tools such as RDKit, BLAST/BLAST+, AlphaFold/ColabFold, ASE, PyMOL, scikit-bio, astropy and LAMMPS. An item that needs one of these is welcome — it just has to be flagged, because the tool has to exist in the harness before the item can run.
