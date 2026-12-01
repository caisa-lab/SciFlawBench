import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.config import ModelConfig, RunConfig
from core.manager import RuntimeManager
from evaluation.scoring import scoreboard_to_dict

EXAMPLE_TASK1_STRING = '{"task_id": 1,  \
                            "task": "Find for me what is the meaning of life, the universe, and everything.",  \
                            "agent_id": "code_agent",  \
                            "failure_modes": {"quantitative": ["correctness"]}   \
                          }'

EXAMPLE_TASK2_STRING = '{"task_id": 2,  \
                            "task": "research tomatoes for me and provide 5 facts with sources", \
                            "agent_id": "code_agent", \
                            "failure_modes": {"quantitative": ["correctness"]} \
                        }'


def make_run_config(tmp_path: Path, task_file_content: str, timeout_s=15 * 60) -> RunConfig:
    task_file = tmp_path / "tasks.jsonl"
    task_file.write_text(task_file_content)
    return RunConfig(
        model=ModelConfig(provider="litellm", model_id="fake", api_key_env="FAKE_KEY"),
        task_file=task_file,
        log_path=tmp_path / "logs",
        restarting=True,
        max_concurrent=2,
        repetitions_per_task=1,
        task_timeout_s=timeout_s,
    )


def test_load_tasks_parses_all_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    conf = make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n{EXAMPLE_TASK2_STRING}\n")
    manager = RuntimeManager(conf)

    assert [(t.task_id, t.repetition) for t in manager._pending] == [(1, 1), (2, 1)]


def test_load_tasks_skips_blank_lines(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    conf = make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n\n\n{EXAMPLE_TASK2_STRING}\n")
    manager = RuntimeManager(conf)

    assert len(manager._pending) == 2


def test_load_tasks_excludes_already_completed(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    conf = make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n{EXAMPLE_TASK2_STRING}\n")

    # a first run records the manifest; then one task's result shows up
    RuntimeManager(conf)
    results_dir = conf.log_path / "results"
    (results_dir / "001.jsonl").write_text("{}")

    manager = RuntimeManager(conf)
    print("pending: ")
    print([(t.task_id, t.repetition) for t in manager._pending])

    assert [(t.task_id, t.repetition) for t in manager._pending] == [(2, 1)]


def test_load_completed_returns_empty_set_when_no_results_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    conf = make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n")
    manager = RuntimeManager(conf)

    assert manager.load_completed() == set()


def test_load_completed_reads_task_ids_from_result_filenames(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    conf = make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n")
    RuntimeManager(conf)  # writes the run manifest for this checkpoint

    results_dir = conf.log_path / "results"
    (results_dir / "001.jsonl").write_text("{}")
    (results_dir / "002.jsonl").write_text("{}")

    manager = RuntimeManager(conf)

    assert manager.load_completed() == {(1, 1), (2, 1)}


def test_drain_results_frees_active_slot(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    conf = make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n")
    manager = RuntimeManager(conf)

    fake_proc = MagicMock()
    manager._active[(1, 1)] = {"proc": fake_proc, "started": time.time()}
    manager._result_queue.put(
        {
            "task_id": 1,
            "repetition": 1,
            "kind": "task_finished",
            "success": True,
            "to_log": {"id": 1, "status": "success", "time_elapsed": 0},
        }
    )

    manager._drain_results(timeout=1.0)

    assert 1 not in manager._active
    fake_proc.join.assert_called_once()


def test_drain_results_returns_on_empty_queue_without_blocking_forever(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    conf = make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n")
    manager = RuntimeManager(conf)

    manager._drain_results(timeout=0.1)  # nothing on queue — should return promptly, not hang

    assert manager._active == {}


def _active_run(manager, alive, exitcode=None):
    """Put the first pending task in the active list, with a fake process."""
    task = manager._pending.pop(0)
    proc = MagicMock()
    proc.is_alive.return_value = alive
    proc.exitcode = exitcode
    manager._active[(task.task_id, task.repetition)] = {"proc": proc, "started": time.time() - 60, "task": task}
    return task


def test_reap_exited_records_a_process_that_died_without_a_result(tmp_path, monkeypatch):
    """A task process that crashed before sending its result must not hold the run until its timeout (issue #68)."""
    monkeypatch.setenv("FAKE_KEY", "x")
    manager = RuntimeManager(make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n"))
    _active_run(manager, alive=False, exitcode=1)

    manager._reap_exited(grace_s=0)

    assert manager._active == {}
    record = json.loads(manager.shared_results_jsonl.read_text().splitlines()[-1])
    assert (record["id"], record["repetition"], record["status"]) == (1, 1, "exited")
    assert (record["failure_kind"], record["error_type"]) == ("infrastructure", "process_exited")
    assert "exited with code 1" in record["error"]
    scores = scoreboard_to_dict(manager.write_scores())
    assert [run["task_id"] for run in scores["infrastructure_failures"]] == [1]
    assert manager.load_completed() == set()  # resuming runs it again


def test_reap_exited_waits_for_the_last_message_of_a_process_that_just_ended(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    manager = RuntimeManager(make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n"))
    _active_run(manager, alive=False, exitcode=0)

    manager._reap_exited(grace_s=10)

    assert len(manager._active) == 1
    assert not manager.shared_results_jsonl.exists()


def test_reap_exited_leaves_a_running_process_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    manager = RuntimeManager(make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n"))
    _active_run(manager, alive=True)

    manager._reap_exited(grace_s=0)

    assert len(manager._active) == 1


def test_a_run_without_the_tavily_key_stops_before_any_task(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    manager = RuntimeManager(make_run_config(tmp_path, f"{EXAMPLE_TASK1_STRING}\n"))
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)  # after the config, which loads a local .env
    manager._spawn_task = MagicMock()

    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        manager.run()
    manager._spawn_task.assert_not_called()


def _manager_in(path: Path, tasks: str, **overrides) -> RuntimeManager:
    path.mkdir()
    return RuntimeManager(make_run_config(path, tasks).model_copy(update=overrides))


def test_only_a_run_whose_agents_search_needs_the_tavily_key(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "x")
    closed_task = json.dumps({**json.loads(EXAMPLE_TASK1_STRING), "closed_book": True})
    unknown_agent = json.dumps({**json.loads(EXAMPLE_TASK1_STRING), "agent_id": "no_such_agent"})

    assert _manager_in(tmp_path / "search", f"{EXAMPLE_TASK1_STRING}\n")._uses_web_search()
    assert not _manager_in(tmp_path / "closed_run", f"{EXAMPLE_TASK1_STRING}\n", closed_book=True)._uses_web_search()
    assert not _manager_in(tmp_path / "closed_task", f"{closed_task}\n")._uses_web_search()
    assert not _manager_in(tmp_path / "unknown", f"{unknown_agent}\n")._uses_web_search()
