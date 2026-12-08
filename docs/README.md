# SciFlawBench Documentation

| Document | Audience | What it covers |
| -------- | -------- | -------------- |
| [`../README.md`](../README.md) | everyone | What the harness is, how to install it, how to configure and run a benchmark |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | everyone | How to contribute, in either of the two tracks (items or harness code) |
| [`task-contribution-guide.md`](task-contribution-guide.md) | domain experts, new task authors | Start here to submit a task: what SciFlawBench is, three real tasks, how to fill in the form, and the checklist before you submit |
| [`../skills/sciflawbench-task-check/SKILL.md`](../skills/sciflawbench-task-check/SKILL.md) | task authors and their AI assistants | A skill for an AI assistant: checks a task draft against the form's format and the review rules, and returns fixed text for each form field |
| [`task-authoring.md`](task-authoring.md) | annotators / domain experts | How to submit, the scope and answer formats, the review process, and how a submission becomes a harness task |
| [`form-import.md`](form-import.md) | maintainers | Setting up the Google Form and importing its submissions as tasks, with authors' details kept off GitHub |
| [`failure-modes.md`](failure-modes.md) | annotators, reviewers | Every failure mode: what it measures, good design, worked example, and the check that implements it. Also how tasks declare their modes and how per-mode scores are aggregated |
| [`tools.md`](tools.md) | annotators, harness developers | Canonical tool names, how a task's tool surface is built, code-executor limits, requested-but-missing tools |
| [`../results/README.md`](../results/README.md) | researchers | Results of experiments run with the harness, as CSV files, with a README for each that explains every column |
| [`../examples/README.md`](../examples/README.md) | harness users | Every run-configuration key, the runner flags, and the judge settings |
| [`../data/README.md`](../data/README.md) | task authors | Task-file layout, task ids and the asset convention |
| [`../data/example/README.md`](../data/example/README.md) | task authors | Task-file fields and the verifier reference |
| [`../SECURITY.md`](../SECURITY.md) | operators | What the harness does and does not protect against |

> `index.html` in this folder is the project landing page and is not part of this documentation set.
