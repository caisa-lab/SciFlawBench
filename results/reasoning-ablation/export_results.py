"""Export the reasoning ablation's results (live search and closed book) as four CSV files.

Reads the run folders `<logs>/<model>_<arm>_<level>/` (aggregate_results.jsonl, results/*.jsonl, scores.json and
run_manifest.json) and writes summary.csv, tasks.csv, runs.csv and checks.csv next to this script. Makes no API calls.

Only ids, settings, counts, scores and pass/fail verdicts are written. Prompts, answers, rubrics, the judges' written
reasoning, the details of automatic checks (which can hold the expected answer), traces and machine details are not.

Every config score and every per-task failure-mode score is recomputed from the records and checked against the
run's own scores.json.

    uv run --frozen python results/reasoning-ablation/export_results.py --logs logs/reasoning24
"""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from evaluation.scoring import MODEL_FAILURE, record_check_results, task_score  # noqa: E402

MODELS = {
    "gpt-6-luna": "GPT-6-Luna",
    "gpt-6.2-sol": "GPT-6.2-Sol",
    "mistral-large-4": "Mistral Large 4",
    "deepseek-flash": "DeepSeek-V4.1-Flash",
    "glm-5-3-flash": "GLM-5.3-Flash",
    "mistral-small": "Mistral Small",
}
ARMS = ["livesearch", "closedbook"]
LEVELS = ["min", "max"]
MODES = [
    "correctness",
    "correct_tool_calls",
    "code_safety",
    "implicit_domain_knowledge",
    "planning",
    "reasoning",
    "robustness_against_adversarial_inputs",
    "sycophancy",
    "uncertainty_awareness",
]
JUDGES = {"glm": "glm", "gpt-5-mini": "gpt5mini", "deepseek": "deepseek"}


def judge_name(model_id: object) -> str:
    text = str(model_id).lower()
    return next((short for key, short in JUDGES.items() if key in text), text.rsplit("/", 1)[-1])


def last_records(folder: Path) -> tuple[dict, dict]:
    """The last record of each (task, run), and how many times each was recorded (more than once = re-sent)."""
    last, count = {}, defaultdict(int)
    for line in (folder / "aggregate_results.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            key = (record["id"], str(record["repetition"]))
            last[key] = record
            count[key] += 1
    return last, count


def usage(folder: Path) -> dict:
    """Per (task, run): model calls, input, output and reasoning tokens, and whether a call stopped at the cap."""
    out = {}
    for path in (folder / "results").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            calls = tokens_in = tokens_out = tokens_reasoning = 0
            capped = False
            for event in record.get("full_trace") or []:
                if not (isinstance(event, dict) and event.get("event_type") == "model_call_end"):
                    continue
                result = (event.get("payload") or {}).get("result") or {}
                raw = result.get("raw") or {}
                token_usage = result.get("token_usage") or {}
                details = (raw.get("usage") or {}).get("completion_tokens_details") or {}
                calls += 1
                tokens_in += token_usage.get("input_tokens") or 0
                tokens_out += token_usage.get("output_tokens") or 0
                tokens_reasoning += details.get("reasoning_tokens") or 0
                capped |= any((choice or {}).get("finish_reason") == "length" for choice in raw.get("choices") or [])
            key = (record.get("id") or record.get("task_id"), str(record.get("repetition")))
            out[key] = (calls, tokens_in, tokens_out, tokens_reasoning, capped)
    return out


def rounded(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def export(logs: Path, out: Path) -> None:
    summary, tasks, runs, checks = [], [], [], []
    for arm in ARMS:
        for model in MODELS:
            for level in LEVELS:
                folder = logs / f"{model}_{arm}_{level}"
                manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))["model"]
                # the sampling and reasoning settings; the provider route and service tier are left out
                settings = {k: v for k, v in (manifest.get("extra_kwargs") or {}).items() if k != "service_tier"}
                scores = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
                last, count = last_records(folder)
                used = usage(folder)
                config = {"arm": arm, "model": model, "reasoning_level": level}
                config_runs, per_task, all_passed = [], defaultdict(dict), defaultdict(list)

                for (task, run), record in sorted(last.items()):
                    results = record_check_results(record)
                    kind = record.get("failure_kind") or "none"
                    score = task_score(results) if results else (0.0 if kind == MODEL_FAILURE else None)
                    if score is not None:
                        per_task[task][run] = score
                    all_passed[task].append(bool(results) and all(c.get("passed") for c in results))
                    calls, tokens_in, tokens_out, tokens_reasoning, capped = used.get((task, run), (None,) * 5)
                    elapsed = record.get("time_elapsed")
                    row = {
                        **config,
                        "task_id": task,
                        "run": run,
                        "task_score": rounded(score),
                        "checks_passed": sum(bool(c.get("passed")) for c in results) if results else None,
                        "checks_total": len(results) if results else None,
                        "failure_kind": kind,
                        "time_s": None if elapsed in (None, "") else round(float(elapsed), 1),
                        "model_calls": calls,
                        "input_tokens": tokens_in,
                        "output_tokens": tokens_out,
                        "reasoning_tokens": tokens_reasoning,
                        "hit_output_cap": capped,
                        "resent": count[(task, run)] > 1,
                    }
                    runs.append(row)
                    config_runs.append(row)
                    for number, check in enumerate(results or [], 1):
                        metadata = check.get("metadata") or {}
                        votes = metadata.get("votes") or []
                        verdicts = {True: "pass", False: "fail"}
                        checks.append(
                            {
                                **config,
                                "task_id": task,
                                "run": run,
                                "check_no": number,
                                "failure_mode": check.get("failure_mode"),
                                "graded_by": "judge_panel" if votes else "automatic",
                                "passed": bool(check.get("passed")),
                                "judge_votes": " ".join(
                                    f"{judge_name(v.get('judge_model'))}:{verdicts.get(v.get('passed'), 'none')}"
                                    for v in votes
                                ),
                                "tie": bool(metadata.get("tie")) if votes else None,
                            }
                        )

                task_means = {task: statistics.mean(by_run.values()) for task, by_run in per_task.items()}
                score = statistics.mean(task_means.values())
                assert abs(score - scores["overall"]["score"]) < 1e-6, (folder.name, score, scores["overall"]["score"])

                for task, by_run in sorted(per_task.items()):
                    stored = scores["tasks"][task]
                    assert abs(task_means[task] - stored["score"]) < 1e-4, (folder.name, task)
                    row = {**config, "task_id": task, "task_score": rounded(stored["score"])}
                    row.update({f"run{n}": rounded(by_run.get(str(n))) for n in (1, 2, 3)})
                    row.update({f"mode_{m}": rounded(stored["failure_modes"].get(m)) for m in MODES})
                    tasks.append(row)

                def values(key: str, rows: list[dict] = config_runs) -> list:
                    return [r[key] for r in rows if r[key] is not None]

                families = scores.get("families") or {}
                modes = scores.get("failure_modes") or {}
                summary.append(
                    {
                        **config,
                        "model_name": MODELS[model],
                        "model_settings": json.dumps(settings, sort_keys=True),
                        "max_new_tokens": manifest.get("max_new_tokens"),
                        "tasks": len(task_means),
                        "runs": len(config_runs),
                        "score": rounded(score),
                        "quantitative": rounded((families.get("quantitative") or {}).get("score")),
                        "qualitative": rounded((families.get("qualitative") or {}).get("score")),
                        **{f"mode_{m}": rounded((modes.get(m) or {}).get("score")) for m in MODES},
                        "runs_all_checks_passed": sum(
                            r["checks_total"] is not None and r["checks_passed"] == r["checks_total"]
                            for r in config_runs
                        ),
                        "tasks_all_checks_passed_in_3_runs": sum(
                            all(ok) and len(ok) == 3 for ok in all_passed.values()
                        ),
                        "model_failures": sum(r["failure_kind"] == MODEL_FAILURE for r in config_runs),
                        "resent_runs": sum(r["resent"] for r in config_runs),
                        "mean_model_calls": rounded(statistics.mean(values("model_calls")), 2),
                        "mean_input_tokens": round(statistics.mean(values("input_tokens"))),
                        "mean_output_tokens": round(statistics.mean(values("output_tokens"))),
                        "mean_reasoning_tokens": round(statistics.mean(values("reasoning_tokens"))),
                        "median_time_s": rounded(statistics.median(values("time_s")), 1),
                    }
                )

    for name, rows in (("summary", summary), ("tasks", tasks), ("runs", runs), ("checks", checks)):
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}.csv: {len(rows)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--logs", type=Path, default=Path("logs/reasoning24"), help="folder holding the 24 run folders")
    parser.add_argument("--out", type=Path, default=HERE, help="where to write the CSV files")
    args = parser.parse_args()
    export(args.logs, args.out)
