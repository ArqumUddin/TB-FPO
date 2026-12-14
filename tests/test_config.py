"""Config files turn into learner settings without silent changes."""

import pytest
import yaml

from tb_fpo import configs, fpopp
from tb_fpo.runlog import REPO


def settings():
    return yaml.safe_load((REPO / "configs" / "fpopp_check.yaml").read_text())


def test_a_task_override_replaces_only_what_it_names():
    config = settings()
    plain = fpopp.config_from_dict(config["learner"])
    ball = fpopp.config_from_dict(config["learner"], config["overrides"]["BallInCup"])
    assert (plain.discount, ball.discount) == (0.995, 0.95)
    assert ball.flow == plain.flow and ball.limits == plain.limits


def test_a_misspelled_setting_is_an_error():
    with pytest.raises(TypeError):
        fpopp.config_from_dict(settings()["learner"], {"discout": 0.9})


# One config laid over another

FULL = {"tasks": {"a": {"seeds": 3, "rungs": [1, 2]}, "b": None}, "rate": 1.0}


def written(folder, **files):
    for name, content in files.items():
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(content))
    return folder / f"{name}.yaml"


def test_only_what_is_named_changes(tmp_path):
    path = written(tmp_path, full=FULL, short={"based_on": "full.yaml", "tasks": {"a": {"rungs": [1]}}})
    assert configs.read(path) == {"tasks": {"a": {"seeds": 3, "rungs": [1]}, "b": None}, "rate": 1.0}
    assert configs.read(tmp_path / "full.yaml") == FULL


def test_parts_can_be_left_out(tmp_path):
    path = written(tmp_path, full=FULL, short={"based_on": "full.yaml", "leave_out": ["tasks.b", "tasks.a.seeds"]})
    assert configs.read(path) == {"tasks": {"a": {"rungs": [1, 2]}}, "rate": 1.0}


@pytest.mark.parametrize("wrong", [{"rat": 2.0}, {"leave_out": ["tasks.c"]}, {"leave_out": ["task.a"]}])
def test_a_misspelled_name_is_an_error(tmp_path, wrong):
    # It would otherwise change nothing, and the full plan would run without anybody noticing.
    with pytest.raises(ValueError, match="full.yaml"):
        configs.read(written(tmp_path, full=FULL, short={"based_on": "full.yaml", **wrong}))
