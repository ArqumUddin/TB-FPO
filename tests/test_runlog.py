"""Every run leaves enough behind to be repeated (rule 7 of the instructions)."""

import json
import subprocess

import pytest
import yaml

from tb_fpo.runlog import start_run


def test_run_directory_holds_config_seed_commit_and_versions(tmp_path):
    config = {"env": "WalkerWalk", "num_envs": 2048}

    run_dir = start_run("smoke", config, seed=3, root=tmp_path)

    assert yaml.safe_load((run_dir / "config.yaml").read_text()) == config
    record = json.loads((run_dir / "run.json").read_text())
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert record["seed"] == 3
    assert record["git_commit"] == head
    assert record["packages"]["mujoco"].startswith("4.0.")
    assert "jax" in record["packages"]


def test_uncommitted_changes_are_flagged(tmp_path):
    record = json.loads((start_run("smoke", {}, 0, tmp_path) / "run.json").read_text())
    status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
    assert record["git_dirty"] == bool(status.strip())


def test_two_runs_of_the_same_seed_do_not_overwrite_each_other(tmp_path):
    first = start_run("smoke", {}, 0, tmp_path)
    second = start_run("smoke", {}, 0, tmp_path)
    assert first != second


def test_a_config_that_cannot_be_written_back_is_refused(tmp_path):
    with pytest.raises(yaml.YAMLError):
        start_run("smoke", {"fn": object()}, 0, tmp_path)
