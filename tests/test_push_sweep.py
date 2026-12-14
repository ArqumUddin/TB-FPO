"""The sweep that sets the push in Phase 4: that every setting differs in its own number, what is counted in its runs,
and the rule that chooses. The runs went through rounds.py with a trainer that learns nothing, so the logs are real."""

import copy
import dataclasses
import functools
import itertools
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from tb_fpo import experiment, push_sweep, rounds, trials
from test_controls import changes
from test_ladder import SETTINGS, Idle, rows_of, section
from test_trials import CONFIGS, script, with_returns

PHASE = with_returns(trials.read(CONFIGS / "phase_4_push.yaml"))
CELLS = [("point_mass", None), ("walker", 1)]
NOISE = {"noise": "scheduled"}

# What every setting lays over the present values: what it changes of the rule, and what else.
CHANGES = {
    "present": ({}, {}), "no push": ({"push": False}, {}),
    "rho_max = 3.33": ({}, {"rho_max": 3.33}), "rho_max = 13.3": ({}, {"rho_max": 13.3}),
    "e_max = 5": ({}, {"e_max": 5.0}), "e_max = 20": ({}, {"e_max": 20.0}),
    "I_e = 0.025": ({}, {"I_e": 0.025}), "I_e = 0.1": ({}, {"I_e": 0.1}), "I_e = 0.2": ({}, {"I_e": 0.2}),
    "I_s = 0.025": ({}, {"I_s": 0.025}), "I_s = 0.1": ({}, {"I_s": 0.1}),
    "I_e = I_s = 0.1": ({}, {"I_e": 0.1, "I_s": 0.1}),
    "rho_max = 13.3, e_max = 20": ({}, {"rho_max": 13.3, "e_max": 20.0}),
    "noise_max = 3": (NOISE, {}), "noise_max = 1.5": ({**NOISE, "noise_max": 1.5}, {}),
    "noise_max = 6": ({**NOISE, "noise_max": 6.0}, {}),
}
PAIRS = {"I_e = I_s = 0.1", "rho_max = 13.3, e_max = 20"}


def number_of(arm, phase=PHASE):
    """The numbers that an arm changes, without the switches."""
    rule, more = changes(arm, phase)
    return {**more, **{name: value for name, value in rule.items() if name not in ("push", "noise")}}


# The shipped config


def test_every_setting_differs_from_the_present_one_in_its_one_number():
    assert {arm: changes(arm, PHASE) for arm in PHASE.config["arms"]} == CHANGES
    for arm in CHANGES:
        more_than_one = {"present": 0, "no push": 0, "noise_max = 3": 0}.get(arm, 2 if arm in PAIRS else 1)
        assert len(number_of(arm)) == more_than_one


def test_every_number_has_a_value_below_and_one_above_the_present_one():
    files = PHASE.files.config
    for name in ("rho_max", "e_max", "I_e", "I_s", "noise_max"):
        present = files["rule"][name] if name in files["rule"] else files[name]
        values = [number_of(arm)[name] for arm in PHASE.config["arms"] if list(number_of(arm)) == [name]]
        assert min(values) < present < max(values), name


def test_rounds_yaml_has_the_numbers_of_one_of_the_settings():
    # Before the sweep those of `present`, and after it those that were chosen. The sweep itself stays what it was.
    used, names = rounds.read(CONFIGS / "rounds.yaml").config, ("rho_max", "e_max", "I_e", "I_s")
    tried = [trials.files_of(PHASE, arm).config for arm in PHASE.config["arms"]]
    assert [used[name] for name in names] in [[config[name] for name in names] for config in tried]
    assert used["rule"]["noise_max"] in [config["rule"]["noise_max"] for config in tried]


def test_all_else_is_as_in_phase_4():
    mine, other = (trials.read(CONFIGS / f"{name}.yaml").files.config for name in ("phase_4_push", "phase_4"))
    swept = {"rho_max", "e_max", "I_e", "I_s"}
    assert {name for name, value in mine.items() if value != other[name]} <= swept | {"rule"}
    assert {**mine["rule"], "noise_max": 0} == {**other["rule"], "noise_max": 0}


def test_the_point_mass_has_every_setting_and_comes_first_and_the_walker_has_fewer():
    planned = trials.jobs(PHASE.config)
    assert [job[:2] for job in planned] == sorted((job[:2] for job in planned), key=CELLS.index)
    arms = [{job.learner for job in planned if job[:2] == cell} for cell in CELLS]
    assert arms[0] == set(CHANGES) and {"present", "no push"} < arms[1] < arms[0]


def test_no_seed_is_one_that_a_later_phase_reports_on():
    # A setting that was chosen for its luck with a seed would look good on the same seed again.
    seeds = {job.seed for job in trials.jobs(PHASE.config)}
    for name in ("phase_3", "phase_4", "phase_5", "phase_6"):
        assert not seeds & {job.seed for job in trials.jobs(trials.read(CONFIGS / f"{name}.yaml").config)}


def test_every_run_can_be_described_and_has_neither_a_judge_nor_the_hidden_utility():
    for job in trials.jobs(PHASE.config):
        about = trials.described(PHASE, job)
        assert yaml.safe_load(yaml.safe_dump(about)) == about
        assert about["arm"]["judge"] is False and "utility" not in about and "p" not in about


def test_there_is_time_for_several_rounds_that_count_in_every_setting():
    for arm, cell in itertools.product(CHANGES, CELLS):
        s = rounds.settings(trials.files_of(PHASE, arm), *cell)
        learner = rounds.fpopp.config_from_dict(rounds.learner(PHASE.files, cell[0]))
        a_round = (s.I_e + s.I_s) * learner.steps_per_iteration + s.K * (s.N_land + s.N_eval) * learner.episode_length
        left = s.simulation_budget - s.I_final * learner.steps_per_iteration - s.N_eval * learner.episode_length
        assert left // a_round * (1 - push_sweep.rule(PHASE).left_out) >= 4, arm


# Made-up runs

S = dataclasses.replace(SETTINGS, K=4, epsilon=2.0, e_max=20.0, w_max=0.25, n_reset=1000)
AWAY, HOME = (0, 3, -3, 6), (0, 0.1, 0.2, 0.3)
COUNT = 4  # rounds of every run, of which the last two count


@functools.cache
def a_log(landed=AWAY, end=AWAY, lost=10.0, J=(100, 100, 100, 100), e_max=20.0, drift=0.0, start=None, last_J=None):
    """What rounds.py writes about a run whose labels stand at these places along a line, when exploring ends and when
    the round does. While exploring the challengers earn `lost` less. `drift` moves everybody a little every round.
    `start` is where the labels are, at both times, in the first two rounds, and `last_J` what they earn in the last."""
    asked = itertools.count()

    def evaluate(state, key, episodes, labels):
        i, at_end = divmod(next(asked), 2)
        final = len(labels) == 1
        places = start if start and i < 2 else end if at_end or final else landed
        x = np.array(places, float) + i * drift
        earned = np.array(last_J if last_J and i >= COUNT - 1 else J, float)
        earned -= (0 if at_end or final else lost) * (np.arange(4) > 0)
        pick = list(labels)
        return rounds.Measured(earned[pick], np.full(len(pick), 0.1), np.stack([x, x], axis=1)[pick],
                               np.full(len(pick), 0.1), [None] * len(pick))
    settings = dataclasses.replace(S, e_max=e_max, simulation_budget=COUNT * (2 * 100 + 4 * 4 * 10) + 100 + 2 * 10)
    with tempfile.TemporaryDirectory() as folder:
        run = rounds.Run(Idle(2, K=4), evaluate, lambda state, k, measured: rounds.Clip(math.nan), trials.NoJudge(),
                         settings, 0, folder)
        result = run.run()
        return json.loads(Path(folder, "settings.json").read_text()), trials._log(Path(folder)), result


GOOD, NOTHING = {}, {"landed": HOME, "end": HOME, "lost": 1.0}


def a_trial(job, finished=True, **how):
    settings, log, result = copy.deepcopy(a_log(**how))
    outcome = {"result": result, "utility": math.nan, "held_out": 100.0, "push": None, "friction": None,
               "gpu_memory_mib": 1, "cpu_seconds": 1.0, "other_seconds": 1.0, "measured": None}
    return trials.Trial(job, None, settings, log, outcome if finished else None, ["abc1234"])


def runs(phase=PHASE, otherwise=NOTHING, **how):
    """All planned runs. `how` says what a setting did, by its name with _ for everything that is no letter or digit.
    A dict by cell tells the tasks apart."""
    plain = lambda arm: re.sub(r"\W+", "_", arm)
    assert how.keys() <= set(map(plain, phase.config["arms"]))
    found = []
    for job in trials.jobs(phase.config):
        mine = how.get(plain(job.learner), otherwise)
        found.append(a_trial(job, **(mine[job[:2]] if job[:2] in mine else mine)))
    return found


def chosen(found, phase=PHASE, family="push"):
    return push_sweep.choose(phase, push_sweep.rows(phase, found), family)


# What is counted


def a_row(phase=PHASE, cell=CELLS[0], arm="present", **how):
    found = [a_trial(job, **how) for job in trials.jobs(phase.config) if (job[:2], job.learner) == (cell, arm)]
    return push_sweep.rows(phase, found)[cell, arm]


def test_a_setting_is_counted_over_the_second_half_of_all_its_runs():
    row = a_row(start=HOME)
    # Three runs with two rounds that count, and three challengers in each. Nobody was away in the first two rounds.
    assert (row.missing, row.rounds, row.placed, row.away, row.back, row.found) == (0, 6, 18, 18, 18, 6)
    assert row.runs == row.runs_away == 3
    assert row.distance == pytest.approx(3) and row.farthest == pytest.approx(6)
    assert row.behaviors == 4 and row.vendi == pytest.approx(4, abs=0.05)
    # They landed 10 below. That is half of the allowance of 20, or 5 epsilon.
    assert row.given_up == pytest.approx(0.5) and row.price == pytest.approx(5)
    assert (row.left, row.followed) == (0, 6)


def test_labels_that_stay_with_the_favorite_have_not_left_it():
    row = a_row(**NOTHING)
    assert row.away == row.back == row.found == row.runs_away == 0 and row.placed == 18 and row.behaviors == 1


@pytest.mark.parametrize("end, J", [(HOME, (100,) * 4), (AWAY, (100, 97, 97, 97))], ids=["went home", "earn less"])
def test_a_challenger_that_left_and_does_not_tie_elsewhere_has_not_come_back(end, J):
    row = a_row(end=end, J=J)
    assert row.away == 18 and row.back == row.found == 0


def test_one_that_never_left_does_not_count_as_back_when_settling_takes_it_away():
    assert a_row(landed=HOME).back == 0


def test_a_label_that_took_over_by_return_counts_as_back():
    row = a_row(last_J=(100, 103, 100, 100))
    # In the last round of each of the three runs the two others are below the new best return.
    assert row.found == 6 and row.back == 3 * (3 + 1)


def test_a_label_without_a_behavior_is_in_no_place():
    run = a_trial(experiment.Job("point_mass", None, "present", 100))
    for e in run.log:
        e["landed"]["spread"][1] = math.inf
    found = push_sweep.rows(PHASE, [run])[CELLS[0], "present"]
    assert (found.placed, found.away, found.missing) == (4, 4, 2)
    for e in run.log:  # and nobody is away from a favorite that is in none
        e["spread"][0], e["D"] = math.inf, [0.0] + [math.inf] * 3
    assert push_sweep.rows(PHASE, [run])[CELLS[0], "present"].back == 0


def test_a_run_that_is_not_finished_counts_as_missing():
    found = runs(otherwise=GOOD)
    found[0] = found[0]._replace(outcome=None)
    row = push_sweep.rows(PHASE, found)[found[0].job[:2], found[0].job.learner]
    assert row.missing == 1 and row.runs == 2 and row.rounds == 4


# The rule


def test_a_clear_winner_is_taken():
    two = {"landed": (0, 3, 0.1, 0.2), "end": (0, 3, 0.1, 0.2)}  # holds two behaviors and the winner four
    choice = chosen(runs(present=two, I_e_0_1=GOOD, e_max_20=two))
    assert choice.name == "I_e = 0.1" and choice.numbers == {"I_e": 0.1}


def test_of_two_that_hold_as_much_the_one_that_gave_up_less_is_taken():
    found = runs(present={"lost": 14.0}, rho_max_3_33={"lost": 6.0}, I_e_0_1={"lost": 8.0})
    assert chosen(found).name == "rho_max = 3.33"
    # In units of epsilon and not of the allowance, or a setting that allows more would look the cheaper one.
    found = runs(e_max_20={"lost": 12.0, "e_max": 40.0}, rho_max_3_33={"lost": 10.0})
    assert chosen(found).name == "rho_max = 3.33"


def test_if_nothing_tells_two_settings_apart_the_first_in_the_config_is_taken():
    assert chosen(runs(otherwise=GOOD, no_push=NOTHING)).name == "present"


def test_the_worst_task_counts():
    two = {"landed": (0, 3, 0.1, 0.2), "end": (0, 3, 0.1, 0.2)}
    three = {"landed": (0, 3, -3, 0.2), "end": (0, 3, -3, 0.2)}
    found = runs(present=dict(zip(CELLS, (GOOD, two))), I_e_0_1=three)
    assert chosen(found).name == "I_e = 0.1"
    assert chosen(runs(present=dict(zip(CELLS, (GOOD, NOTHING))))).name is None  # it has to pass on both


def test_if_none_passes_nothing_is_chosen_and_the_report_says_so():
    found = runs()
    choice = chosen(found)
    assert choice.name is None and choice.numbers is None and "No setting passes" in choice.text
    ending = section(push_sweep.report(PHASE, found), "## The choice")
    assert ending.count("**No setting passes.**") == 2 and "` is taken.**" not in ending


def test_a_setting_whose_favorites_are_dragged_along_does_not_pass():
    dragged = {"drift": 1.5}
    assert chosen(runs(present=dragged)).name is None
    # It is held against the runs without the push, where favorites may move as much because they still learn.
    assert chosen(runs(present=dragged, no_push={**NOTHING, "drift": 1.5})).name == "present"


def test_the_limits_themselves_still_pass():
    limits = push_sweep.Rule(left_out=0.5, found=0.5, dragged=0.1, equal=0.1)
    row = a_row()._replace(rounds=10, found=5, left=2, followed=10)
    without = a_row(**NOTHING)._replace(rounds=10, left=1, followed=10)
    assert push_sweep.passes(row, without, limits) is True
    assert push_sweep.passes(row._replace(found=4), without, limits) is False
    assert push_sweep.passes(row._replace(left=3), without, limits) is False


@pytest.mark.parametrize("arm", ["I_e = 0.1", "no push"])
def test_nothing_is_settled_while_a_run_is_missing_that_could_change_the_choice(arm):
    found = [t for t in runs(present=GOOD, I_e_0_1=GOOD) if t.job != experiment.Job("walker", 1, arm, 101)]
    choice = chosen(found)
    assert choice.name is None and "Not settled" in choice.text and "walker, rung 1, seed 101" in choice.text
    assert ("`present`" in choice.text) is (arm == "I_e = 0.1")  # what it would be without the missing one


def test_a_missing_run_of_a_setting_that_has_failed_already_does_not_matter():
    found = runs(present=GOOD)  # everybody else did nothing, on the point mass too
    found = [t for t in found if t.job != experiment.Job("walker", 1, "I_e = 0.1", 101)]
    assert chosen(found).name == "present"


def test_a_setting_that_was_not_run_on_every_task_cannot_be_taken():
    found = runs(present={"landed": (0, 3, 0.1, 0.2), "end": (0, 3, 0.1, 0.2)}, I_e_0_2=GOOD)
    assert "I_e = 0.2" not in {job.learner for job in trials.jobs(PHASE.config, "walker")}
    choice = chosen(found)
    assert choice.name == "present"
    # But nobody should have to find out alone that it did well.
    assert "`I_e = 0.2`" in choice.text


def test_the_noise_schedule_has_a_choice_of_its_own():
    found = runs(present=GOOD, noise_max_6=GOOD, noise_max_3=GOOD)
    assert chosen(found).name == "present" and chosen(found, family="noise").name == "noise_max = 3"
    assert chosen(runs(noise_max_6=GOOD), family="noise").numbers == {"noise_max": 6.0}
    assert chosen(runs(present=GOOD), family="noise").name is None


def test_the_rule_is_the_same_for_every_task_and_cannot_see_the_judge_or_the_hidden_utility():
    found = runs(present=GOOD)
    before = push_sweep.report(PHASE, found)
    for i, t in enumerate(found):
        t.outcome["utility"] = t.outcome["measured"] = i
        for e in t.log:
            e.update(utility={"0": i}, favorite_is_wanted=bool(i % 2), y=0.1 * (i % 9), votes={"1": i % 5})
    assert push_sweep.report(PHASE, found) == before
    assert not any(isinstance(value, dict) for value in PHASE.config["choice"].values())


# What is refused


def changed(tmp_path, change):
    for name in ("rounds.yaml", "phase_1.yaml", "census.yaml", "feature_scales.yaml", "feature_scales.json"):
        (tmp_path / name).write_text((CONFIGS / name).read_text())
    config = yaml.safe_load((CONFIGS / "phase_4_push.yaml").read_text())
    change(config)
    (tmp_path / "phase_4_push.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return tmp_path / "phase_4_push.yaml"


@pytest.mark.parametrize("change, named", [
    (lambda c: c["choice"].update(draged=0.1), "draged"), (lambda c: c["choice"].pop("dragged"), "dragged"),
    (lambda c: c["choice"].update(found=50), "found"), (lambda c: c.pop("choice"), "choice"),
    (lambda c: c["arms"]["e_max = 20"]["changes"].update(emax=1), "emax"),
    (lambda c: c["groups"]["walker"]["arms"].append("presnet"), "presnet"),
    (lambda c: c["groups"]["walker"]["arms"].remove("no push"), "walker, rung 1"),
], ids=["misspelled", "missing", "percent", "no rule", "number", "arm", "no reference"])
def test_a_misspelled_rule_or_setting_is_refused_before_anything_is_trained(tmp_path, monkeypatch, change, named):
    monkeypatch.setattr(trials, "run_missing", lambda *args: pytest.fail("it would have trained"))
    monkeypatch.setattr("sys.argv", ["phase_4_push.py", "--config", str(changed(tmp_path, change))])
    with pytest.raises(ValueError, match=named):
        trials.main("phase_4_push.py", "", push_sweep.report, push_sweep.rule)


# The report


def test_the_report_has_one_row_per_setting_and_ends_with_the_choice():
    text = push_sweep.report(PHASE, runs(present=GOOD))
    for cell, name in zip(CELLS, ("### point_mass", "### walker, rung 1")):
        rows = rows_of(section(text, name))
        assert [r["Setting"] for r in rows] == [arm for arm in PHASE.config["arms"] if arm in {
            job.learner for job in trials.jobs(PHASE.config) if job[:2] == cell}]
        passes = {r["Setting"]: r["Passes"] for r in rows}
        assert passes.pop("present") == "**yes**" and passes.pop("no push") == "-" and set(passes.values()) == {"no"}
    present, = (r for r in rows_of(section(text, "### walker, rung 1")) if r["Setting"] == "present")
    assert present["Away when exploring ended"] == "18 of 18" and present["How far"] == "3.00, at most 6.00"
    assert present["Runs in which one was"] == "3 of 3" and present["Back in the band"] == "18 of 18"
    assert present["Given up while exploring"] == "5.0 epsilon (50%)"
    assert present["The favorite left its place"] == "0 of 6"
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings[-1] == "## The choice"
    ending = section(text, "## The choice")
    assert "`present` is taken" in ending and "at least 50%" in ending and "before any run" in ending


def test_the_report_answers_first_whether_anybody_left():
    summary = lambda found: next(line for line in push_sweep.report(PHASE, found).splitlines()
                                 if line.startswith("**What came out.**"))
    assert "in 0 of 3 runs on point_mass and in 0 of 3 runs on walker, rung 1" in summary(runs())
    assert "in 3 of 3 runs on point_mass" in summary(runs(present=GOOD))
    assert "No run with the present values has finished yet." in summary([])


def test_the_report_says_what_was_not_swept_and_that_no_reward_is_touched():
    text = " ".join(push_sweep.report(PHASE, []).split())
    assert "rule 5" in text and "no reward" in text
    for name in ("rho_min", "I_final", "delta", "epsilon"):
        assert name in text[text.index("**What was not swept.**"):]


def test_the_report_can_be_written_before_there_is_any_run():
    text = push_sweep.report(PHASE, [])
    assert f"Runs finished: 0 of {len(trials.jobs(PHASE.config))}" in text and "Not settled" in text
    assert "nan" not in text.lower() and "None" not in text


def test_the_script_writes_the_report_of_its_own_config(monkeypatch, tmp_path):
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(trials, "REPO", tmp_path)
    monkeypatch.setattr(trials, "read", lambda path: PHASE._replace(runs=tmp_path / "runs" / "phase_4_push"))
    monkeypatch.setattr("sys.argv", ["phase_4_push.py", "--config", "configs/phase_4_push.yaml", "--no-train"])
    module, called = script("phase_4_push"), []
    assert module.push_sweep is push_sweep
    trials.main(module.__file__, module.__doc__, push_sweep.report, lambda phase: called.append(phase.name))
    assert called == ["phase_4_push"]
    assert (tmp_path / "reports" / "phase_4_push.md").read_text().startswith("# Phase 4")


@pytest.mark.parametrize("name", ["phase_4_push", "phase_6"])
def test_the_comments_say_how_many_runs_and_hours_every_group_takes(name):
    # The owner plans nights by them.
    phase, minutes, seen = trials.read(CONFIGS / f"{name}.yaml"), {"point_mass": 4, "walker": 30}, set()
    said = dict(re.findall(r"^  (\w+):  # (.* hours.*)$", (CONFIGS / f"{name}.yaml").read_text(), re.M))
    assert list(said) == list(phase.config["groups"])
    for group, words in said.items():
        planned = trials.jobs(phase.config, group=group)
        new = [job for job in planned if job not in seen]
        seen |= set(planned)
        assert words.startswith(f"{len(planned)} runs") and (
            len(new) == len(planned) or f"{len(new)} are not in the group" in words)
        if group not in ("method", "generators"):  # these have other tasks, and arms that take longer
            hours = sum(minutes[job.task] for job in new) / 60 * phase.files.config["simulation_budget"]
            assert int(re.search(r"(\d+) hours", words)[1]) == pytest.approx(hours, rel=0.06)
