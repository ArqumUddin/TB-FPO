"""The controls of Section 7.4 that change one setting of the method, and the runs of Phase 6: every control differs
in its own component and in nothing else. Nothing but toys and made-up measurements is run here."""

import dataclasses
import json
import sys
import types

import mujoco
import numpy as np
import pytest
import yaml

import tb_fpo
from tb_fpo import experiment, judge, quality, references, rounds, schedule, tasks, trials
from test_rounds import (S, SHORT, SMALL, Fixed, at, budget, clip, decide, invented_run, log_of, make_run, standing,
                         trainer, watched)
from test_trials import CONFIGS, phase, script, told, toy, with_returns
from test_trials import budget as room
from test_trials import row

PHASE = trials.read(CONFIGS / "phase_6.yaml")

# What every control lays over rounds.yaml: what it changes of the rule, and what else.
CHANGES = {
    "no push": ({"push": False}, {}),
    "no gate": ({"gate": False, "weight": "beta_max"}, {}),
    "floor only": ({"weight": "beta_epsilon", "settle": False}, {}),
    "immediate commitment": ({"commitment": "immediate"}, {}),
    "choose last": ({"commitment": "last"}, {}),
    "coin": ({}, {"p": 0.5}),
    "oracle": ({}, {"p": 1.0}),
    "ungraded": ({"graded": False}, {}),
    "undirected": ({"eta_max": 0.0}, {}),
    "no scout": ({"scout": False}, {}),
    "random direction": ({"direction": "random"}, {}),
    "constant radius, rho_max": ({"radius": "rho_max"}, {}),
    "constant radius, rho_min": ({"radius": "rho_min"}, {}),
}
# The sweep of the radius, in the same form, and the version of a task in which nothing is acceptable.
RADIUS = {
    "rho_max = 3.33": ({}, {"rho_max": 3.33}), "rho_max = 13.3": ({}, {"rho_max": 13.3}),
    "rho_min = 0.5": ({}, {"rho_min": 0.5}), "rho_min = 2": ({}, {"rho_min": 2.0}),
    "n0 = 2": ({"n0": 2.0}, {}), "n0 = 8": ({"n0": 8.0}, {}),
}
NOTHING = "nothing acceptable"
# The parts of a round's plan in which it may differ from the method's. Targets lie at distance rho.
PLANNED = {
    "no push": {"beta", "beta_epsilon"}, "no gate": {"beta"}, "floor only": {"beta"}, "immediate commitment": {"w"},
    "choose last": {"w"}, "coin": set(), "oracle": set(), "ungraded": {"x", "rho", "beta", "targets"},
    "undirected": {"eta", "targets"}, "no scout": {"targets"}, "random direction": {"g", "targets"},
    "constant radius, rho_max": {"rho", "targets"}, "constant radius, rho_min": {"rho", "targets"},
}


def job(arm="TB-FPO", seed=0, task="point_mass", rung=None):
    return experiment.Job(task, rung, arm, seed)


def changes(arm, phase=PHASE):
    """What the shipped config changes for an arm, worked out from the settings that its runs get."""
    base, mine = phase.files.config, trials.files_of(phase, arm).config
    rule = {name: value for name, value in mine["rule"].items() if value != base["rule"][name]}
    return rule, {name: value for name, value in mine.items() if name != "rule" and value != base[name]}


def settings(arm, s=S):
    return dataclasses.replace(s, **changes(arm)[0])


@pytest.fixture(scope="module")
def situations():
    """What stood before a round and what it measured, from made-up runs of the method, with the round's seed."""
    found = []
    for seed in range(8):
        steps = invented_run(seed, judge.SimulatedJudge(0.85, seed))
        found += [((seed, i), before, measured) for i, (before, _, measured, *_) in enumerate(steps)]
    return found


def planned(before, s, seeds):
    plan = rounds.plan(before, s, np.random.default_rng(seeds), rounds.fixed_direction(s, seeds[0], 3))._asdict()
    return {**plan.pop("direction")._asdict(), **plan}


# The method


def test_the_defaults_are_the_method_also_in_the_config():
    for name, (method, *_) in rounds.CHOICES.items():
        assert getattr(S, name) == method == PHASE.files.config["rule"][name]
    assert changes("TB-FPO") == ({}, {}) and PHASE.files.config == rounds.read(CONFIGS / "rounds.yaml").config
    assert PHASE.files.config["p"] == 0.85


def test_the_defaults_give_the_numbers_from_before_there_were_controls():
    # Written down with the code as it was then. They have both kinds of switch, a directed search and a recycling.
    expected = [
        (0, None, [1, 1], 6.0, 6.666667, 0.25, 0.0, 0.0, 1.0, 0.128722, 100.00246, [], 3.0),
        (0, None, [], 5.356389, 5.894333, 0.35, 0.0, 0.0, 2.0, 0.246088, 100.00246, [], 1.0),
        (2, "return", [], 4.769562, 5.190141, 0.416667, 0.0, 0.0, 1.881397, 0.420803, 101.15338, [], 2.0),
        (0, "judge", [4, 4], 4.400552, 4.74733, 0.409945, 0.0, 0.0, 1.769377, 0.480042, 101.15338, [], 2.999457),
        (0, None, [], 4.466579, 4.826561, 0.403342, 0.4, 1.27986, 2.769377, 0.404883, 104.48951, [], 1.0),
        (0, None, [], 3.975584, 4.237367, 0.454552, 0.4, 0.32789, 3.769377, 0.482934, 104.48951, [], 0.0),
        (0, None, [], 3.585331, 3.769063, 0.492579, 0.4, 0.0, 4.769377, 0.590539, 104.48951, [1, 2, 3], 0.0),
        (0, None, [], 3.280664, 3.403463, 0.521934, 0.4, 2.39927, 5.769377, 0.452826, 104.48951, [], 0.0),
        (1, "return", [], 3.73587, 3.949711, 0.545279, 0.4, 22.21025, 5.09976, 0.421412, 104.48951, [], 1.0),
        (1, None, [], 3.892942, 4.138198, 0.530214, 0.4, -14.48462, 6.09976, 0.430415, 104.48951, [3], 0.0)]
    run = invented_run(7, judge.SimulatedJudge(0.85, 7), length=len(expected))
    for (before, plan, _, after, entry), (favorite, by, votes, *numbers, recycled, vendi) in zip(run, expected,
                                                                                                strict=True):
        assert (after.favorite, entry["by"], list(entry["votes"].values())) == (favorite, by, votes)
        assert entry["recycled"] == recycled
        assert [plan.rho, plan.beta, plan.w[before.favorite], plan.direction.eta, np.nansum(plan.targets), after.n,
                after.ybar, after.J_ref, entry["vendi"]] == pytest.approx([*numbers, vendi], abs=1e-5)


# What a control changes


def test_every_control_of_the_proposal_that_is_one_setting_is_an_arm():
    assert {name: changes(name) for name in CHANGES} == CHANGES
    assert set(PHASE.config["groups"]["controls"]["arms"]) == {"TB-FPO", *CHANGES}


@pytest.mark.parametrize("arm", CHANGES)
def test_a_control_plans_its_own_component_differently_and_the_rest_alike(arm, situations):
    s, different = settings(arm), set()
    for seeds, before, _ in situations:
        mine, methods = planned(before, s, seeds), planned(before, S, seeds)
        different |= {part for part in methods if not np.array_equal(mine[part], methods[part], equal_nan=True)}
    assert different == PLANNED[arm]


@pytest.mark.parametrize("arm", [arm for arm in CHANGES if arm not in ("no gate", "choose last")])
def test_a_control_of_the_search_or_the_shares_decides_like_the_method(arm, situations):
    # The coin and the oracle are another judge, so here both get the same one.
    for seeds, before, measured in situations:
        mine, methods = (rounds.decide(before, *measured, lambda k: clip(k / 4), judge.SimulatedJudge(0.85, 3), s)
                         for s in (settings(arm), S))
        assert str(mine) == str(methods)


def test_the_judge_of_an_arm_is_right_as_often_as_the_arm_says(toy, phase):
    phase = phase._replace(config=PHASE.config)
    phase.runs.mkdir(parents=True)
    asked = {}
    for arm in ("TB-FPO", "coin", "oracle", "immediate commitment, p = 0.7"):
        trials.prepare(phase, job(arm), phase.runs)
        asked[arm] = rounds.prepare.call_args.args[0].config["p"]
    assert asked == {"TB-FPO": 0.85, "coin": 0.5, "oracle": 1.0, "immediate commitment, p = 0.7": 0.7}


# Each of them on its own


def pushes_of(calls, each):
    return [[push for _, _, push in calls[i : i + each]] for i in range(0, len(calls), each)]


def calm(state, key, episodes, labels):
    """Two rivals that never change, so that two runs decide alike whatever they were trained with."""
    J, z, spread = (x[list(labels)] for x in row([100, 100, 99], [0, 3, -3]))
    return rounds.Measured(J, np.full(len(J), 0.1), z, spread, [None] * len(J))


@pytest.fixture
def both(watched, trainer, budget, tmp_path):
    """Runs the method and one control on the same measurements. Gives both logs, results, and pushes per round."""
    def run(arm):
        found = []
        for name in ("TB-FPO", arm):
            watched.clear()
            s = dataclasses.replace(settings(name, budget), y_stop=0.0)
            made = make_run(trainer, tmp_path / name, s, asked=Fixed(votes=1), evaluate=calm)
            result = made.run()
            found.append((log_of(tmp_path / name), result, pushes_of(watched[: -s.I_final], s.I_e + s.I_s)))
        return found
    return run


def same_push(a, b, *apart):
    return all(np.array_equal(getattr(a, f), getattr(b, f)) for f in a._fields if f not in apart)


def test_without_the_push_nothing_is_charged_and_the_log_says_so(both):
    (log, result, pushed), (mine, my_result, unpushed) = both("no push")
    for e, m, round_, others in zip(log, mine, pushed, unpushed, strict=True):
        assert m["beta"] == m["beta_epsilon"] == 0 < e["beta_epsilon"] < e["beta"]
        # The tether of the favorite and those of the settle phase are bonuses too.
        assert all(not np.asarray(b.weight).any() and np.asarray(a.weight).all() for a, b in zip(round_, others))
        assert all(same_push(a, b, "weight", "means") for a, b in zip(round_, others))  # the means follow the training
        assert all(e[k] == m[k] for k in e if k not in ("beta", "beta_epsilon"))
    assert result == my_result


def test_with_the_floor_only_a_round_explores_to_its_end_at_the_lowest_weight(both):
    (log, result, pushed), (mine, my_result, floor) = both("floor only")
    I_e = SHORT.I_e
    for e, m, round_, others in zip(log, mine, pushed, floor, strict=True):
        assert m["beta"] == m["beta_epsilon"] == e["beta_epsilon"]
        assert all(same_push(a, b, "weight", "means") for a, b in zip(round_[:I_e], others[:I_e]))
        for push in others:
            np.testing.assert_allclose(push.weight, m["beta_epsilon"])
            assert same_push(push, others[0], "means")  # nobody is tied to where exploring has left it
        assert not same_push(round_[-1], others[-1], "weight", "means")
    # It trains and measures as much as the method, so a budget buys as many rounds.
    assert result == my_result and len(log) == len(mine)


def test_without_the_gate_the_judge_meets_every_behavior_whatever_it_earns():
    s, asked = settings("no gate"), Fixed(votes=4)
    J, z, spread = [100, 20, 150, 100], at(0, 3, -3, 6), [0, 0, 0, 0]
    _, methods = decide(standing(), J, z, spread, judge=Fixed(votes=4))
    assert methods["bins"] == ["favorite", "behind", "ahead", "rival"] and methods["by"] == "return"
    after, entry = decide(standing(), J, z, spread, judge=asked, s=s)
    assert entry["bins"] == ["favorite", "rival", "rival", "rival"] and entry["votes"] == {1: 4, 2: 4, 3: 4}
    assert entry["by"] == "judge" and after.favorite == 2
    # The wanted one is installed far below the band, which is what the gate would have kept from happening.
    after, entry = decide(standing(), [100, 20, 90, 90], z, [0, 0, 5, 5], judge=Fixed(votes=4), s=s)
    assert after.favorite == 1 and after.J_ref == 100
    # What is held is still counted by the method's band, or the two could not be compared.
    assert entry["held"] == [0]


def test_without_the_gate_a_label_still_needs_a_behavior_of_its_own():
    s = settings("no gate")
    _, entry = decide(standing(), [100, 20, 20, np.nan], at(0, 0.5, 3, 6), [0, 0, 0.6, 0], judge=Fixed(votes=4), s=s)
    assert entry["bins"] == ["favorite", "duplicate", "mixed", "behind"] and entry["votes"] == {}
    # Before any return is on record too. The method would let return choose here.
    first = standing()._replace(J_ref=-np.inf)
    _, entry = decide(first, [100, 200, 90, 90], at(0, 3, 0, 0), np.zeros(4), judge=Fixed(votes=0), s=s)
    assert entry["votes"] == {1: 0} and entry["installed"] is None


def test_without_the_gate_the_weight_is_at_its_ceiling_in_every_round(situations):
    s = settings("no gate")
    assert {planned(before, s, seeds)["beta"] for seeds, before, _ in situations} == {S.e_max / (S.K - 1)}


def test_the_first_verdict_gives_the_favorite_the_largest_share_at_once():
    s, share = settings("immediate commitment"), lambda before: planned(before, s, (0, 0))["w"]
    before = standing(n=2.0)
    assert share(before).tolist() == schedule.shares(2 / 6, 4, S.w_max, 0).tolist()  # nobody has been judged yet
    before, entry = decide(before, [100, 100, 90, 90], judge=Fixed(votes=4), s=s)
    assert entry["installed"] == 1 and share(before)[1] == S.w_max
    assert planned(before, s, (0, 0))["c"] == schedule.confidence(before.n, S.n0) < 0.5  # confidence stays what it is
    # Whoever is the favorite has it, also when the first verdict was that the old one holds.
    before, _ = decide(before, [90, 90, 104, 90], s=s)
    assert share(before)[2] == S.w_max
    held, _ = decide(standing(), [100, 100, 90, 90], judge=Fixed(votes=2), s=s)
    assert share(held)[0] == S.w_max
    unread, _ = decide(standing(), [100, 100, 90, 90], judge=Fixed(votes=None), s=s)
    assert share(unread)[0] == 0.25  # no answer could be read, so there was no verdict


LATE = dataclasses.replace(SHORT, commitment="last", n_reset=3, y_stop=0.5)
# Label 2 learns late. From the second round to the fourth nobody gains more than epsilon = 2.
LEARNING = [row([40, 40, 40], [0, 3, -3]), row([100, 100, 99], [0, 3, -3]), row([100, 100, 100], [0, 3, -3]),
            row([101, 100, 100], [0, 3, -3])]


def chosen_last(trainer, folder, rows, s=LATE, **more):
    asked = judge.SimulatedJudge(1.0, 0)
    run = make_run(trainer, folder, dataclasses.replace(s, **more), asked, evaluate=told(rows, then=AssertionError()))
    return run.run(), log_of(folder), run


def test_choosing_last_asks_the_judge_once_when_no_label_gains_any_more(watched, trainer, tmp_path):
    result, log, _ = chosen_last(trainer, tmp_path, LEARNING)
    assert [e["calls"] for e in log] == [0, 0, 0, 9] and [e["y"] is None for e in log] == [True, True, True, False]
    assert all(e["w"] == pytest.approx([1 / 3] * 3) for e in log)
    assert log[0]["votes"] == {"1": None, "2": None} and log[3]["votes"] == {"1": 4, "2": 0}
    assert result["favorite"] == 1 and result["stop"] == log[-1]["stop"] == "judged" and result["calls"] == 9
    # There is one grade only, so it is the mean grade. Smoothed from 0 it could never be acceptable.
    assert result["ybar"] == log[3]["y"] == pytest.approx(0.875) and result["acceptable"]
    for _, shares, push in watched[-LATE.I_final :]:  # the closing stage follows, as after any other run
        assert shares.tolist() == [0, 1, 0] and not np.asarray(push.weight).any()


def test_until_then_return_chooses_the_favorite_as_in_the_method(trainer, tmp_path):
    rows = [row([40, 40, 40], [0, 3, -3]), row([60, 80, 60], [0, 3, -3]), *[row([90, 100, 100], [0, 3, -3])] * 3]
    _, log, _ = chosen_last(trainer, tmp_path, rows)
    assert [(e["installed"], e["by"], e["calls"]) for e in log[:2]] == [(None, None, 0), (1, "return", 0)]
    assert log[-1]["calls"] > 0 and not any(e["calls"] for e in log[:-1])


def test_choosing_last_waits_for_a_round_in_which_return_has_nothing_to_say(trainer, tmp_path):
    # Label 2 is the last to converge, in the fourth round. Right then label 1 earns more than anybody before and is
    # installed without the judge, who gets the round after it.
    rows = [row(J, [0, 3, -3]) for J in ([100, 100, 90], [100, 100, 100], [100, 100, 100], [100, 103, 100],
                                         [100, 103, 103])]
    result, log, _ = chosen_last(trainer, tmp_path, rows)
    assert [(e["by"], e["calls"]) for e in log] == [(None, 0)] * 3 + [("return", 0), (None, 5)]
    assert log[-1]["votes"] == {"2": 0} and result["favorite"] == 1 and result["stop"] == "judged"


def test_choosing_last_chooses_in_the_last_round_that_fits_if_the_labels_never_converge(trainer, tmp_path):
    rows = [row([40 + 10 * i, 40 + 10 * i, 40 + 10 * i], [0, 3, -3]) for i in range(4)]
    result, log, _ = chosen_last(trainer, tmp_path, rows, simulation_budget=room(4))
    assert [e["calls"] for e in log] == [0, 0, 0, 9]
    assert result["stop"] == "simulation budget" and result["favorite"] == 1 and result["acceptable"]


def test_a_label_that_was_recycled_does_not_have_to_converge_again():
    # Two stalled challengers would otherwise take turns, and the judge would never be asked.
    s, asked = dataclasses.replace(S, commitment="last"), Fixed()
    before = standing()
    for J in ([100, 50, 80, 99], [100, 50, 85, 99], [100, 50, 90, 99], [100, 70, 90, 99]):
        before, entry = decide(before, J, judge=asked, s=s)
    assert entry["recycled"] == [] and asked.calls == 0  # label 2 gained 5 in its last three rounds
    before, entry = decide(before, [100, 90, 90, 99], judge=asked, s=s)
    assert asked.calls > 0  # label 1 had been recycled after the third round and gained 40 since


def test_choosing_last_goes_on_where_it_was_stopped(trainer, tmp_path):
    whole = make_run(trainer, tmp_path / "whole", LATE)
    partly = make_run(trainer, tmp_path / "partly", LATE)
    for run in (whole, whole, partly, partly):
        run.round()
    again = make_run(trainer, tmp_path / "partly", LATE)
    assert again.standing.returns == whole.standing.returns and len(again.standing.returns) == 2


def test_ungraded_means_that_confidence_alone_opens_the_search(situations):
    s = settings("ungraded")
    for seeds, before, _ in situations:
        mine = planned(before, s, seeds)
        assert mine["x"] == 1 - mine["c"]
    # The judge grades as before, and the run still ends with a good grade only.
    after, entry = decide(standing(), [100, 90, 90, 90], judge=Fixed(grade=0.8), s=s)
    assert entry["y"] == 0.8 and after.ybar == pytest.approx(0.2)


def test_undirected_still_says_how_good_the_model_is(situations):
    s, trusted = settings("undirected"), 0
    for seeds, before, _ in situations:
        mine, methods = planned(before, s, seeds), planned(before, S, seeds)
        assert mine["eta"] == 0 and np.isnan(mine["targets"]).all() and mine["accuracy"] == methods["accuracy"]
        trusted += methods["eta"] > 0
    assert trusted  # or there was nothing to switch off


def test_without_a_scout_the_others_keep_their_targets(situations):
    directed = 0
    for seeds, before, _ in situations:
        mine, methods = (planned(before, s, seeds)["targets"] for s in (settings("no scout"), S))
        sent, sent_by_method = (np.isfinite(t).all(axis=1) for t in (mine, methods))
        if sent.any():
            directed += 1
            assert sent.sum() == S.K - 1 and sent_by_method.sum() == S.K - 2
            np.testing.assert_array_equal(mine[sent_by_method], methods[sent_by_method])
    assert directed


def test_a_random_direction_is_the_same_in_every_round_of_a_run_and_another_one_per_seed(trainer, budget, tmp_path):
    drawn = []
    for seed in (0, 1):
        s = settings("random direction", budget)
        make_run(trainer, tmp_path / str(seed), s, seed=seed).run()
        log = log_of(tmp_path / str(seed))
        g = {tuple(e["g"]) for e in log[1:]}
        assert len(g) == 1 and np.linalg.norm(*g) == pytest.approx(1)
        # It comes from the seed, so a run that was stopped goes on with the same one.
        again = make_run(trainer, tmp_path / str(seed), s, seed=seed)
        np.testing.assert_allclose(again.fixed, *g)
        drawn += g
    assert drawn[0] != drawn[1]


@pytest.mark.parametrize("end", ["rho_min", "rho_max"])
def test_a_constant_radius_is_the_same_in_every_round_and_the_weight_still_follows_the_schedule(end, situations):
    s = settings(f"constant radius, {end}")
    mine = [planned(before, s, seeds) for seeds, before, _ in situations]
    assert {m["rho"] for m in mine} == {getattr(S, end)}
    assert [m["beta"] for m in mine] == [planned(before, S, seeds)["beta"] for seeds, before, _ in situations]
    # What a successor inherits is measured with rho_max as before.
    after, _ = decide(standing(n=8.0), [100, 103, 90, 90], s=s)
    assert after.n == pytest.approx(8 * schedule.retention(3.0, S.rho_max))


# What is refused


@pytest.mark.parametrize("name", rounds.CHOICES)
def test_a_choice_that_does_not_exist_is_refused(name):
    with pytest.raises(ValueError, match=name):
        dataclasses.replace(S, **{name: "fasle"})


@pytest.fixture
def copied(tmp_path):
    """Writes phase_6.yaml next to copies of the other configs, after a change."""
    for name in ("rounds.yaml", "phase_1.yaml", "census.yaml", "feature_scales.yaml", "feature_scales.json"):
        (tmp_path / name).write_text((CONFIGS / name).read_text())

    def write(change):
        config = yaml.safe_load((CONFIGS / "phase_6.yaml").read_text())
        change(config)
        (tmp_path / "phase_6.yaml").write_text(yaml.safe_dump(config))
        return trials.read(tmp_path / "phase_6.yaml", tmp_path / "runs")
    return write


@pytest.mark.parametrize("change, named", [
    (lambda c: c["arms"]["no gate"]["changes"]["rule"].update(gaet=False), "gaet"),
    (lambda c: c["arms"]["coin"]["changes"].update(pp=0.5), "pp"),
    (lambda c: c["arms"]["coin"].update(chnages={}), "chnages"),
    (lambda c: c["groups"]["controls"]["arms"].append("no puhs"), "no puhs"),
    # The push is switched by the arm itself. Said twice, one of the two would win in silence.
    (lambda c: c["arms"]["ungraded"]["changes"]["rule"].update(push=False), "push"),
], ids=["setting", "number", "word", "arm", "push"])
def test_a_misspelled_control_is_refused_before_anything_is_trained(copied, change, named):
    copied(lambda config: None)
    with pytest.raises(ValueError, match=named):
        copied(change)


def test_a_misspelled_choice_of_an_arm_is_refused_when_the_run_is_described(copied):
    found = ready(copied(lambda c: c["arms"]["floor only"]["changes"]["rule"].update(weight="beta_epsilom")))
    with pytest.raises(ValueError, match="beta_epsilom"):
        trials.described(found, job("floor only"))


# The runs of Phase 6


def ready(phase):
    """The owner fills these in after Phase 2."""
    phase = with_returns(phase)
    wanted = {task: spec or [{"quantity": "return", "low": 0, "high": 1, "weight": 1.0}]
              for task, spec in phase.files.config["utility"].items()}
    return phase._replace(files=phase.files._replace(config={**phase.files.config, "utility": wanted}))


def jobs(group=None, task=None):
    return trials.jobs(PHASE.config, task, group)


def test_the_method_runs_on_every_task_and_rung_of_phase_1():
    plan = yaml.safe_load((CONFIGS / "phase_1.yaml").read_text())["tasks"]
    cells = {(task, rung) for task, cell in plan.items() for rung in cell.get("rungs", [None])}
    assert {j[:2] for j in jobs("method")} == cells and {j.learner for j in jobs("method")} == {"TB-FPO"}


def test_every_control_runs_on_the_same_tasks_and_seeds_as_the_method():
    by_arm = {arm: {(j.task, j.rung, j.seed) for j in jobs("controls") if j.learner == arm}
              for arm in PHASE.config["groups"]["controls"]["arms"]}
    assert len(set(map(frozenset, by_arm.values()))) == 1
    assert by_arm["TB-FPO"] <= {(j.task, j.rung, j.seed) for j in jobs("method")}


def test_the_judge_is_swept_for_the_method_and_for_immediate_commitment():
    found = {}
    for arm in PHASE.config["groups"]["judge"]["arms"]:
        files = trials.files_of(PHASE, arm)
        assert changes(arm)[0] in ({}, {"commitment": "immediate"})
        found.setdefault(files.config["rule"]["commitment"], []).append(files.config["p"])
    assert found == {"gradual": [1.0, 0.85, 0.7, 0.6], "immediate": [1.0, 0.85, 0.7, 0.6]}


def test_a_group_can_run_alone_and_a_run_that_two_groups_share_is_done_once():
    groups = {name: jobs(name) for name in PHASE.config["groups"]}
    assert list(groups) == ["method", "controls", "judge", "generators", "radius", "unacceptable"]
    assert len(jobs()) == len(set(jobs())) < sum(map(len, groups.values()))
    assert set(jobs()) == set().union(*groups.values())
    for found in groups.values():
        assert [j.seed for j in found] == sorted(j.seed for j in found)  # a part of a group covers every cell
    assert {j.task for j in jobs("controls", "walker")} == {"walker"}
    with pytest.raises(ValueError, match="contrals"):
        jobs("contrals")
    with pytest.raises(ValueError, match="push_t"):
        jobs("controls", "push_t")
    with pytest.raises(ValueError, match="method"):
        trials.jobs(trials.read(CONFIGS / "phase_5.yaml").config, group="method")


def test_every_run_of_phase_6_can_be_described_once_the_owner_has_filled_in_the_numbers():
    found, seen = ready(PHASE), {}
    for j in jobs():
        if j.seed == 0:
            about = trials.described(found, j)
            assert yaml.safe_load(yaml.safe_dump(about)) == about
            seen.setdefault(json.dumps([about["settings"], about["p"], about["utility"]]), []).append(j)
    # No two arms are the same run under two names. Tasks of equal length may share their numbers.
    assert all(len({j.learner for j in same}) == 1 for same in seen.values())


@pytest.mark.parametrize("task", ["xarm_reach", "quadruped"])
def test_a_task_for_which_nobody_has_said_what_is_wanted_is_refused_before_anything_is_trained(task, tmp_path):
    found = with_returns(trials.read(CONFIGS / "phase_6.yaml", tmp_path))
    with pytest.raises(ValueError, match="what the simulated judge wants"):
        trials.run_missing("phase.py", "phase.yaml", found, task)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("arm", PHASE.config["arms"])
def test_every_arm_runs_from_start_to_end(arm, toy, phase):
    toy.rule = dataclasses.replace(toy.rule, simulation_budget=room(3))
    phase = phase._replace(config=PHASE.config)
    trials.run(phase, job(arm))
    folder = trials.started(phase)[job(arm)]
    written = json.loads((folder / "settings.json").read_text())
    assert {name: written[name] for name in changes(arm)[0]} == changes(arm)[0]
    assert json.loads((folder / "outcome.json").read_text())["result"]["rounds"] == 3


def test_a_group_is_chosen_on_the_command_line(phase, monkeypatch, tmp_path):
    chosen = []
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(trials, "REPO", tmp_path)
    monkeypatch.setattr(trials, "read", lambda path: phase._replace(config=PHASE.config))
    monkeypatch.setattr(trials, "run_missing", lambda *args: chosen.append(args[3:]) or [])
    monkeypatch.setattr("sys.argv", ["phase_6.py", "--config", "c.yaml", "--group", "judge", "--task", "walker"])
    # The report is another module's work. Here it only has to be asked.
    ladder = types.ModuleType("tb_fpo.ladder")
    ladder.report = lambda phase, found: f"{phase.name}, {len(found)} runs"
    monkeypatch.setitem(sys.modules, "tb_fpo.ladder", ladder)
    monkeypatch.setattr(tb_fpo, "ladder", ladder, raising=False)
    phase_6 = script("phase_6")
    trials.main(phase_6.__file__, phase_6.__doc__, phase_6.report)
    assert chosen == [("walker", "judge")]
    assert (tmp_path / "reports" / f"{phase.name}.md").read_text() == f"{phase.name}, 0 runs"


# The sweep of the radius


def test_every_number_of_the_radius_is_tried_below_and_above_its_value_and_nothing_else_changes():
    assert {arm: changes(arm) for arm in RADIUS} == RADIUS
    assert changes("n0 = 8")[0].keys() == {"n0"}  # the name in rounds.yaml of what the proposal calls n_0
    files = PHASE.files.config
    for name in ("rho_max", "rho_min", "n0"):
        present = files["rule"][name] if name in files["rule"] else files[name]
        tried = [{**rule, **more}[name] for rule, more in RADIUS.values() if name in {**rule, **more}]
        assert len(tried) == 2 and min(tried) < present < max(tried)


def test_the_radius_is_swept_on_the_runs_of_the_controls_beside_the_constant_radii():
    group = PHASE.config["groups"]["radius"]
    assert set(group["arms"]) == {"TB-FPO", *RADIUS, "constant radius, rho_max", "constant radius, rho_min"}
    assert group["tasks"] == PHASE.config["groups"]["controls"]["tasks"]
    found = ready(PHASE)
    s = {arm: rounds.settings(trials.files_of(found, arm), "walker", 1) for arm in ("TB-FPO", *RADIUS)}
    for arm in RADIUS:
        mine, methods = (dataclasses.asdict(s[name]) for name in (arm, "TB-FPO"))
        assert {name for name in mine if mine[name] != methods[name]} == {arm.split(" ")[0]}
    assert s["rho_min = 2"].delta == s["TB-FPO"].delta  # what counts as another behavior stays the same
    assert s["rho_min = 0.5"].rho_min == 0.5 * s["TB-FPO"].delta


# The version of a task in which nothing is acceptable


def liked(task, arm=NOTHING):
    return rounds.preference(trials.files_of(PHASE, arm).config, task)


def test_one_rule_moves_the_hidden_utility_of_every_task_and_the_method_is_left_alone():
    assert changes(NOTHING) == ({}, {"utility_stretch": 3.0})
    for task, spec in PHASE.files.config["utility"].items():
        if spec is None:
            with pytest.raises(ValueError, match="what the simulated judge wants"):
                liked(task)
            continue
        for old, new in zip(spec, liked(task), strict=True):
            assert new["high"] - new["low"] == pytest.approx(3 * (old["high"] - old["low"]))
            assert {**new, "high": None} == {**old, "high": None}
    # Every other arm gets exactly the numbers of rounds.yaml.
    for arm in set(PHASE.config["arms"]) - {NOTHING}:
        assert liked("walker", arm) == PHASE.files.config["utility"]["walker"]
        assert trials.files_of(PHASE, arm).config["utility_stretch"] == 1
    # What was run before this was added is still the same run.
    assert trials.described(ready(PHASE), job())["utility"] == PHASE.files.config["utility"]["point_mass"]


def tallest(model):
    """The highest that the walker's torso can be above its lowest point, in any posture."""
    data, rng, best = mujoco.MjData(model), np.random.default_rng(0), (0.0, None)
    feet = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    low, high = model.jnt_range[3:].T
    for i in range(6000):
        data.qpos[:] = 0
        # At first anywhere, and then close to the best posture so far.
        joints = rng.uniform(low, high) if i < 3000 else best[1] + rng.normal(0, 0.05, len(low))
        data.qpos[3:] = np.clip(joints, low, high)
        mujoco.mj_kinematics(model, data)
        ends = [data.geom_xpos[g][2] - abs(data.geom_xmat[g][8]) * model.geom_size[g][1] - model.geom_size[g][0]
                for g in feet]
        height = data.body("torso").xpos[2] - min(ends)
        best = max(best, (height, data.qpos[3:].copy()), key=lambda found: found[0])
    return best[0]


def test_nothing_that_can_be_attained_is_acceptable_and_the_better_one_is_still_better():
    y_stop = PHASE.files.config["rule"]["y_stop"]
    # The clearance is the smallest of a whole episode, so it is never more than at the start of it.
    model = tasks.load("point_mass").mj_model
    item, start = model.geom("fragile"), np.array([-0.7, 0.0])
    farthest = np.linalg.norm(start - item.pos[:2]) - item.size[0] - model.geom("mass").size[0]
    height = tallest(tasks.load("walker", 1).mj_model)
    assert farthest == pytest.approx(0.706, abs=1e-3) and 1.3 < height < 1.5  # what phase_6.yaml says
    for task, quantity, most in (("point_mass", "clearance", farthest), ("walker", "torso_height", height)):
        wanted = PHASE.files.config["utility"][task][0]["high"]
        grade = lambda x: judge.utility({quantity: x}, liked(task))
        assert grade(most) < 0.9 * y_stop  # with room to spare
        assert judge.utility({quantity: most}, liked(task, "TB-FPO")) >= y_stop  # and on the task itself it is fine
        # From the unwanted motion to the best there can be, more is always better.
        low = PHASE.files.config["utility"][task][0]["low"]
        grades = [grade(x) for x in np.linspace(low, most, 50)]
        assert grades[0] == 0 and (np.diff(grades) > 0).all() and grade(wanted) == pytest.approx(1 / 3)


def test_the_judge_of_that_version_compares_like_the_one_of_the_task():
    heights = np.random.default_rng(0).uniform(0.2, 1.4, (200, 2))
    for a, b in heights:
        clips = [[judge.Clip(judge.utility({"torso_height": x}, liked("walker", arm))) for x in (a, b)]
                 for arm in (NOTHING, "TB-FPO")]
        told = [judge.SimulatedJudge(1.0, 0).compare(*pair) for pair in clips]
        # From 1.23 m on the task's own utility calls both perfect. This one still tells them apart.
        assert told[0] == int(b > a) and (told[1] == told[0] or min(a, b) > 1.23)


def test_a_run_in_which_nothing_is_acceptable_ends_with_its_budget_and_without_a_closing_stage(trainer, tmp_path):
    grades = lambda x: judge.utility({"torso_height": 0.2 + 1.2 * x}, liked("walker"))

    def asked(u):
        return Fixed(votes=0, grade=grades(u))
    s = dataclasses.replace(SHORT, simulation_budget=room(8), c_stop=0.5)
    ends = {}
    for name, made in (("nothing", asked(1.0)), ("the task", Fixed(votes=0, grade=1.0))):
        ends[name] = make_run(trainer, tmp_path / name, s, made, evaluate=calm).run()
    assert ends["the task"]["acceptable"] and ends["the task"]["stop"] == "confident"
    assert ends["nothing"]["acceptable"] is False and ends["nothing"]["stop"] == "simulation budget"
    assert 0 < ends["nothing"]["ybar"] < s.y_stop and ends["nothing"]["rounds"] == 8


def test_a_misspelled_name_in_the_new_groups_is_refused(copied):
    for change, named in (
            (lambda c: c["arms"][NOTHING]["changes"].update(utility_strech=3.0), "utility_strech"),
            (lambda c: c["arms"]["n0 = 2"]["changes"]["rule"].update(n_0=2.0), "n_0"),
            (lambda c: c["groups"]["radius"]["arms"].append("rho_max = 12"), "rho_max = 12"),
            (lambda c: c["groups"]["unacceptable"]["arms"].append("nothing acceptible"), "nothing acceptible")):
        with pytest.raises(ValueError, match=named):
            copied(change)


# Where the wanted behavior is


@pytest.mark.parametrize("task", ["point_mass", "push_t"])
def test_the_wanted_drawn_motion_is_the_one_that_the_simulated_judge_likes_best(task):
    config, env = PHASE.files.config, tasks.load(task)
    # Snapshots of the drawn paths, with the numbers of the model in the order of its joints.
    to_qpos = {"point_mass": lambda psi: psi.reshape(-1, 2),
               "push_t": lambda psi: np.c_[psi.reshape(-1, 6)[:, :4], np.zeros(len(psi) // 6)]}[task]
    likes = []
    for motion in references.MOTIONS[task]():
        _, clearance = quality.route_and_clearance(task, env, to_qpos(np.asarray(motion))[:, None])
        likes.append(judge.utility({"clearance": clearance.min()}, config["utility"][task]))
    assert int(np.argmax(likes)) == config["wanted"][task] and max(likes) > 0.9 > min(likes) + 0.5


def test_the_wanted_walk_is_upright_and_the_tasks_without_a_preference_have_no_wanted_place():
    config = PHASE.files.config
    height = float(references.MOTIONS["walker"]()[config["wanted"]["walker"]][0])
    assert judge.utility({"torso_height": height}, config["utility"]["walker"]) > 0.9
    assert all(config["wanted"][task] is None for task, spec in config["utility"].items() if spec is None)
