"""Config files turn into learner settings without silent changes."""

import pytest
import yaml

from tb_fpo import fpopp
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
