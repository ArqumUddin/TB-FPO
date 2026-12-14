"""The short plan is a part of the full one (docs/FULL_PLAN.md), and differs from it only where it says so."""

import collections
import importlib.util

import pytest

from tb_fpo import configs, fpopp, push_sweep, rounds, trials
from tb_fpo.runlog import REPO

FOLDER = REPO / "configs"
PHASES = ["phase_3", "phase_4_push", "phase_4", "phase_5", "phase_6"]
CELLS = {("point_mass", None), ("walker", 1)}


def script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_walker_trains_half_as_long_and_nothing_else_about_the_learners_changes():
    full, short = (configs.read(FOLDER / name) for name in ("phase_1.yaml", "short_plain.yaml"))
    assert short["tasks"].keys() == {"walker", "point_mass"} and short["tasks"]["walker"]["rungs"] == [1]
    walker = full["tasks"]["walker"]["learners"]
    assert short["tasks"]["walker"]["learners"] == {
        "ppo": walker["ppo"], "fpopp": {**walker["fpopp"], "num_timesteps": walker["fpopp"]["num_timesteps"] // 2}}
    assert short["tasks"]["point_mass"] == full["tasks"]["point_mass"]
    assert short["evaluation"] == full["evaluation"]


def test_the_short_census_counts_fewer_runs_by_the_same_rules():
    full, short = (configs.read(FOLDER / name) for name in ("census.yaml", "short_census.yaml"))
    same = full.keys() - {"policies", "fewer_seeds"}
    assert {k: short[k] for k in same} == {k: full[k] for k in same}
    plan = configs.read(FOLDER / short["policies"])
    count = collections.Counter(job[:3] for job in script("phase_2").planned(short, plan))
    assert count == {(*cell, learner): n for cell in CELLS for learner, n in (("ppo", 20), ("fpopp", 10))}


@pytest.mark.parametrize("name", PHASES)
def test_a_short_phase_stays_on_the_two_small_tasks_with_the_short_learners(name):
    full, short = (trials.read(FOLDER / f"{prefix}{name}.yaml") for prefix in ("", "short_"))
    jobs = trials.jobs(short.config)
    assert jobs and {job[:2] for job in jobs} <= CELLS
    assert set(jobs) <= set(trials.jobs(full.config))  # a part of the full plan and nothing new
    assert short.runs != full.runs  # or two lengths of training would share a folder
    steps = lambda phase: fpopp.config_from_dict(rounds.learner(phase.files, "walker")).num_timesteps
    assert steps(short) * 2 == steps(full)
    # The rule and every number of the method are those of the full plan.
    ours = lambda phase: {k: v for k, v in phase.files.config.items() if k not in
                          ("policies", "census", "reference_return")}
    assert ours(short) == ours(full)


def test_how_many_runs_each_short_phase_has():
    count = {name: collections.Counter(job[0] for job in trials.jobs(trials.read(FOLDER / f"short_{name}.yaml").config))
             for name in PHASES}
    assert count == {"phase_3": {"point_mass": 3, "walker": 3}, "phase_4_push": {"point_mass": 18},
                     "phase_4": {"point_mass": 6, "walker": 6}, "phase_5": {"point_mass": 3, "walker": 3},
                     "phase_6": {"point_mass": 15, "walker": 15}}


def test_the_short_phase_6_has_the_method_and_the_two_controls_that_matter_most():
    phase = trials.read(FOLDER / "short_phase_6.yaml")
    assert {job.learner for job in trials.jobs(phase.config)} == {"TB-FPO", "no push", "coin"}


def test_the_short_sweep_can_apply_its_rule():
    phase = trials.read(FOLDER / "short_phase_4_push.yaml")
    push_sweep.rule(phase)  # raises if there are no runs without the push to compare with


@pytest.mark.parametrize("name", PHASES)
def test_a_short_phase_can_write_its_report_before_any_run(name):
    phase = trials.read(FOLDER / f"short_{name}.yaml")
    report = push_sweep.report if name == "phase_4_push" else script(name).report
    assert report(phase, trials.collect(phase))
