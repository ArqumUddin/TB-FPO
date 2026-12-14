"""The report of Phase 6: what it counts, what it leaves open, and that nothing is dropped in silence. All runs here are
made up. Those of `made_up_run` went through rounds.py with a trainer that learns nothing, so their logs are real."""

import dataclasses
import itertools
import json
import math
import re
import types
import typing

import jax.numpy as jnp
import numpy as np
import pytest

from tb_fpo import experiment, judge, ladder, rounds, spacing, tasks, trials
from tb_fpo.runlog import REPO

CONFIGS = REPO / "configs"
TOP = 200.0  # the census's top return in all of these tests, so epsilon is 6
EVERYTHING = {"push": True, "judge": True}
CELL = ("walker", 1)


def a_phase(tmp_path, arms=(ladder.METHOD,), grid=None, seeds=6, plain=0):
    files = rounds.read(CONFIGS / "rounds.yaml")
    everywhere = {task: {r: TOP for r in top} if isinstance(top, dict) else TOP
                  for task, top in files.config["reference_return"].items()}
    files = files._replace(config={**files.config, "reference_return": everywhere},
                           census={**files.census, "seeds": plain})
    arms = arms if isinstance(arms, dict) else {name: EVERYTHING for name in arms}
    config = {"rounds": "rounds.yaml", "seeds": list(range(seeds)), "tasks": grid or {"walker": [1]}, "arms": arms}
    return trials.Phase("phase_6", config, files, tmp_path / "runs" / "phase_6")


def entry(i, u, **changes):
    """One round that label 0 survives, with two labels and nobody to compare."""
    return {"round": i, "favorite": 0, "installed": None, "by": None, "c": 0.2, "x": 1.0, "rho": 3.0, "beta": 60.0,
            "w": [0.6, 0.4], "accuracy": 0.5, "eta": 0.0, "J": [TOP, TOP - 1], "z": [[0.0] * 12, [3.0] * 12],
            "spread": [0.1, 0.1], "landed": {"J": [TOP, TOP - 30], "z": [[0.0] * 12] * 2, "spread": [0.1, 0.1]},
            "J_ref": TOP, "new_J_ref": TOP, "D": [0.0, 3.0], "bins": ["favorite", "rival"], "votes": {},
            "utility": {"0": u}, "realized_radius": 2.0, "held": [0, 1], "behaviors": 2, "vendi": 1.9,
            "calls": 5, "total_calls": 5 * (i + 1), "steps": 1000 * (i + 1), "seconds": 1.0, "stop": None, **changes}


MEASURED = {"energy_per_distance": 400.0, "recovery": 1.0, "friction_return": 190.0, "payload_return": 180.0}


def a_trial(seed=0, utilities=(0.0, 0.0, 1.0), arm=ladder.METHOD, cell=CELL, finished=True, J=TOP, slipped=False,
            final=None, measured=MEASURED, log=None, **changes):
    """A run whose favorites had these hidden utilities, one per round. The last one is that of its final policy."""
    log = log if log is not None else [entry(i, u, **changes) for i, u in enumerate(utilities)]
    settings = {"K": 2, "M": 4, "epsilon": 6.0, "e_max": 60.0, "delta": 1.0, "y_stop": 0.5, "rho_min": 1.0,
                "rho_max": 6.0}
    result = {"stop": "confident", "acceptable": True, "rounds": len(log), "favorite": 0, "J": J, "J_ref": TOP,
              "slipped": slipped, "calls": 5 * len(log), "steps": 1000 * len(log) + 500, "z": [0.0] * 12, "spread": 0.1}
    outcome = {"result": result, "utility": utilities[-1] if final is None else final, "held_out": J, "push": J,
               "friction": J, "gpu_memory_mib": 1000, "cpu_seconds": 10.0, "other_seconds": 1.0}
    if measured:
        outcome["measured"] = measured
    job = experiment.Job(*cell, arm, seed)
    return trials.Trial(job, None, settings, log, outcome if finished else None, ["abc1234"])


def plain_runs(phase, learner, utilities, J=TOP, cell=CELL, **measured):
    """Finished policies of Phase 1 as Phase 2 leaves them. `measured` changes or, with None, removes a quantity."""
    low, high = (phase.files.config["utility"]["walker"][0][k] for k in ("low", "high"))
    for seed, u in enumerate(utilities):
        folder = phase.runs.parent / "phase_1" / f"{learner}-{cell[1]}-{seed}"
        folder.mkdir(parents=True)
        job = experiment.Job(*cell, learner, seed)
        curve = [{"steps": s, "seconds": s, "return": J} for s in (0, 10)]
        (folder / "result.json").write_text(json.dumps({
            "job": job._asdict(), "curve": curve, "steps_per_iteration": 1, "held_out": J, "push": J, "friction": J,
            "gpu_memory_mib": 1, "cpu_seconds": 1}))
        found = {"return": J, "z": [0.0] * 12, "spread": 0.1, **MEASURED, "torso_height": low + u * (high - low),
                 **measured}
        (folder / "measure.json").write_text(json.dumps({k: v for k, v in found.items() if v is not None}))


def section(text, title):
    """What stands under a heading, up to the next one of the same size or larger."""
    level = re.match("#+", title)[0]
    return re.split(rf"\n#{{1,{len(level)}}} ", text[text.index(f"\n{title}\n") + 1 :], maxsplit=1)[0]


def rows_of(text):
    """Every table row as a dict from the header to the cell."""
    rows, header = [], None
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")] if line.startswith("|") else None
        if cells is None:
            header = None
        elif header is None:
            header = cells
        elif set(cells) != {"---"}:
            rows.append(dict(zip(header, cells, strict=True)))
    return rows


# Intervals


def test_the_interval_of_a_share_is_wilsons():
    # The example of 8 in 10 that textbooks give.
    share = ladder.rate(8, 10)
    assert (share.low, share.middle, share.high) == pytest.approx((0.4902, 0.8, 0.9433), abs=1e-4)


@pytest.mark.parametrize("n", [1, 5, 20])
def test_none_and_all_of_n_still_have_an_interval_that_stays_between_0_and_1(n):
    none, every = ladder.rate(0, n), ladder.rate(n, n)
    assert none.low == 0 and 0 < none.high < 1 and none.middle == 0
    assert every.high == 1 and 0 < every.low < 1 and every.middle == 1
    assert every.low == pytest.approx(1 - none.high)
    if n == 20:
        assert none.high == pytest.approx(0.1611, abs=1e-4)


def test_a_share_of_nothing_can_be_anything():
    nothing = ladder.rate(0, 0)
    assert (nothing.low, nothing.middle, nothing.high) == (0, None, 1)
    assert ladder.above(ladder.rate(20, 20), nothing) is None


def test_the_interval_of_a_median_comes_from_ranks_and_takes_never_as_the_slowest():
    twenty = ladder.typical(list(range(1, 21)))
    assert (twenty.low, twenty.middle, twenty.high) == (6, 10.5, 15)  # the ranks that every table of them gives
    ten = ladder.typical([3, 1, 2, 4, 5, 6, 7, 8, math.inf, math.inf])
    assert (ten.low, ten.middle, ten.high) == (2, 5.5, math.inf)
    few = ladder.typical([1, 2, 3, 4, 5])  # the chance that all five lie on one side is over 5%
    assert few.middle == 3 and (few.low, few.high) == (-math.inf, math.inf)
    some = ladder.typical([1.0, None, math.nan, 3.0])
    assert some.middle == 2 and (some.n, some.of) == (2, 4)


def test_one_is_above_the_other_only_if_the_intervals_are_apart():
    assert ladder.above(ladder.rate(20, 20), ladder.rate(2, 20)) is True
    assert ladder.above(ladder.rate(2, 20), ladder.rate(20, 20)) is False
    assert ladder.above(ladder.rate(12, 20), ladder.rate(8, 20)) is None
    assert ladder.above(ladder.typical([1] * 6), ladder.typical([1] * 6)) is None


# What is read from a log


def test_a_round_says_when_the_wanted_behavior_first_became_the_favorite():
    first = ladder.first_reached(a_trial(utilities=(0.0, 0.2, 0.9, 0.1, 0.9)), 0.5)
    assert (first.rounds, first.steps, first.calls) == (3, 0.003, 15)  # steps are in millions
    never = ladder.first_reached(a_trial(utilities=(0.0, 0.2)), 0.5)
    assert set(never) == {math.inf}
    unknown = ladder.first_reached(a_trial(log=[{**entry(0, 1.0), "utility": {}}]), 0.5)
    assert set(unknown) == {None}  # not recorded, which is not the same as never


def test_the_favorite_that_counts_is_the_one_that_the_round_leaves_behind():
    log = [entry(0, 0.0, installed=1, utility={"0": 0.0, "1": 1.0}, by="judge")]
    assert ladder.first_reached(a_trial(log=log), 0.5).rounds == 1


def test_every_verdict_is_read_with_both_utilities_and_the_distance():
    log = [entry(0, 0.0, votes={"1": 3, "2": None}, utility={"0": 0.2, "1": 0.9, "2": 0.5}, D=[0.0, 3.0, 4.0],
                 J=[200.0, 199.0, 198.0])]
    verdict, = ladder.verdicts(a_trial(log=log))  # what could not be read is no verdict
    assert (verdict.rival, verdict.favorite, verdict.distance, verdict.votes, verdict.M) == (0.9, 0.2, 3.0, 3, 4)
    assert verdict.earned_more is False  # so return alone would have chosen the worse one


def test_a_log_without_the_new_fields_says_not_recorded_and_not_zero(tmp_path):
    phase = a_phase(tmp_path)
    bare = {"round", "favorite", "installed", "by", "c", "rho", "w", "J", "z", "spread", "J_ref", "votes", "steps",
            "seconds", "total_calls", "behaviors"}
    found = [a_trial(seed, measured=None, log=[{k: v for k, v in entry(i, 1.0).items() if k in bare} for i in range(2)])
             for seed in range(6)]
    text = ladder.report(phase, found)
    by_round = rows_of(section(text, "## The search, round by round"))
    assert [r["Realized radius"] for r in by_round] == ["not recorded"] * 2
    assert all(r["Directedness"] == r["After exploring"] == "not recorded" for r in by_round)
    method, = (r for r in rows_of(section(text, "## The reward ladder")) if r["Learner"] == ladder.METHOD)
    assert method["Energy per distance (J/m)"] == method["Rounds until then"] == "not recorded"
    assert method["PrefRate"].startswith("100% (6 of 6)")  # this one is in outcome.json


# The whole report


def test_the_report_of_a_phase_without_any_run(tmp_path):
    phase = a_phase(tmp_path, [ladder.METHOD, "no push", "coin"], {"walker": [1, 2, 3], "push_t": None}, plain=3)
    text = ladder.report(phase, [])
    assert "Runs finished: 0 of 72" in text and "No run has finished yet." in text
    assert text.count("cannot be told") >= 4
    assert "held on" not in text and "nan" not in text.lower() and "inf" not in re.findall(r"\w+", text.lower())
    lost = rows_of(section(text, "## Runs that are missing or do not count"))
    assert len(lost) == 4 and all("coin (all 6)" in r["Never started"] for r in lost)


def test_the_report_can_be_written_before_the_reference_returns_are_known(tmp_path):
    phase = a_phase(tmp_path, plain=1)
    nothing = {"walker": {1: None, 2: None, 3: None}}
    phase = phase._replace(files=phase.files._replace(config={**phase.files.config, "reference_return": nothing}))
    plain_runs(phase, "ppo", [1.0])
    text = ladder.report(phase, [])
    row, = (r for r in rows_of(section(text, "## The reward ladder")) if r["Learner"] == "PPO")
    assert "not known" in row["PrefRate"]


def test_the_ladder_has_every_rung_with_both_plain_learners_and_the_method(tmp_path):
    phase = a_phase(tmp_path, grid={"walker": [1, 2], "push_t": None}, plain=4)
    plain_runs(phase, "ppo", [0.0, 0.0, 0.0, 1.0])
    plain_runs(phase, "fpopp", [1.0, 1.0])
    found = [a_trial(seed, (0.0, 1.0)) for seed in range(6)]
    text = ladder.report(phase, found)
    ladder_text = section(text, "## The reward ladder")
    assert "### walker" in ladder_text and "### push_t" in ladder_text
    walker = rows_of(section(text, "### walker"))
    assert [(r["Rung"], r["Learner"]) for r in walker] == [
        (rung, name) for rung in "12" for name in ("PPO", "FPO++", ladder.METHOD)]
    ppo, fpopp, method = walker[:3]
    assert ppo["PrefRate"].startswith("25% (1 of 4)") and fpopp["PrefRate"].startswith("100% (2 of 2)")
    assert "2 missing" in fpopp["PrefRate"] and "missing" not in ppo["PrefRate"]
    assert method["PrefRate"].startswith("100% (6 of 6), 61% to 100%")
    assert (method["Rounds until then"], method["Million steps until then"], method["Judge's calls until then"]) == (
        "2 (2 to 2)", "0.002 (0.002 to 0.002)", "10 (10 to 10)")
    summary = text[text.index("**What came out.**") : text.index("The four claims:")]
    assert "TB-FPO in 6 of 6 runs, PPO in 1 of 4 runs, FPO++ in 2 of 2 runs" in summary
    assert (f"{ladder.METHOD} against PPO: cannot be told, as the intervals overlap. "
            f"{ladder.METHOD} against FPO++: cannot be told, as runs are missing.") in summary
    assert "push_t" not in summary  # no run of the method yet, and the table says so
    assert ppo["Rounds until then"] == "-"  # nobody looked before its training was over
    assert method["Energy per distance (J/m)"] == "400 (400 to 400)" and ppo["Recovers from a push"].startswith("1.00")


@pytest.mark.parametrize("method, plain, said", [(1.0, 0.0, "more often."), (0.0, 1.0, "**less often.**")])
def test_the_summary_says_who_ended_in_the_wanted_behavior_more_often(tmp_path, method, plain, said):
    phase = a_phase(tmp_path, plain=6)
    plain_runs(phase, "ppo", [plain] * 6)
    text = ladder.report(phase, [a_trial(seed, (method,)) for seed in range(6)])
    summary = text[text.index("**What came out.**") : text.index("The four claims:")]
    assert f"{ladder.METHOD} against PPO: {said}" in summary and "FPO++ has no run yet" in summary


def test_a_gaussian_arm_is_held_against_plain_ppo_alone(tmp_path):
    gaussian = {**EVERYTHING, "changes": {"rule": {"policy": "gaussian"}}}
    phase = a_phase(tmp_path, {ladder.METHOD: EVERYTHING, "no push": EVERYTHING, "Gaussian": gaussian}, plain=6)
    for learner in ("ppo", "fpopp"):
        plain_runs(phase, learner, [0.0] * 6)
    text = ladder.report(phase, [a_trial(seed, (1.0,), arm) for seed in range(6) for arm in phase.config["arms"]])
    summary = text[text.index("**What came out.**") : text.index("The four claims:")]
    assert "- walker, rung 1: Gaussian in 6 of 6 runs, PPO in 0 of 6 runs. Gaussian against PPO: more often." in summary
    assert "Gaussian against FPO++" not in text and "no push against" not in text


def test_replacement_is_told_for_every_quality_and_less_energy_is_better(tmp_path):
    phase = a_phase(tmp_path, grid={"walker": [1, 2, 3]}, plain=6)
    for rung in (1, 2, 3):
        plain_runs(phase, "fpopp", [1.0] * 6, cell=("walker", rung))
    found = [a_trial(seed, (1.0,), cell=("walker", rung), measured={**MEASURED, **changed}) for seed in range(6)
             for rung, changed in ((1, {"energy_per_distance": 300.0, "friction_return": 180.0}), (2, {}), (3, {}))]
    text = ladder.report(phase, found)
    start = "- Replacement, walker, rung {}: next to the plain FPO++ on rung 3 "
    assert (start.format(1) + "the method is better in energy per distance and worse in return on changed friction. "
            "Nothing can be told about recovery from a push and return with a payload, as the intervals overlap."
            ) in text
    assert (start.format(2) + "nothing can be told about energy per distance, recovery from a push, return on changed "
            "friction and return with a payload, as the intervals overlap.") in text


def test_the_number_of_reward_terms_is_that_of_the_task_list():
    written = (REPO / "docs" / "TASKS.md").read_text()
    table = re.findall(r"^\| (\w+) \| -?[\d.]+ \|(.*)\|$", written, re.M)
    assert len(table) == len(tasks.locomotion.get_default_config("SpotFlatTerrainJoystick").reward_config.scales)
    for rung in (1, 2, 3):
        assert ladder.terms("quadruped", rung) == sum("x" in cells.split("|")[rung - 1] for _, cells in table)
    assert [ladder.terms("walker", rung) for rung in (1, 2, 3)] == [1, 3, 3]
    assert all(ladder.terms(task, None) > 0 for task in ("push_t", "xarm_reach", "point_mass"))


def test_a_run_that_never_found_the_wanted_behavior_is_the_slowest_and_not_left_out(tmp_path):
    phase = a_phase(tmp_path)
    found = [a_trial(seed, (0.0, 1.0)) for seed in range(2)] + [a_trial(seed, (0.0, 0.0)) for seed in range(2, 6)]
    text = ladder.report(phase, found)
    method, = (r for r in rows_of(section(text, "## The reward ladder")) if r["Learner"] == ladder.METHOD)
    assert method["Wanted one was once the favorite"] == "2 of 6"
    assert method["Rounds until then"] == "never (2 to never)" and method["PrefRate"].startswith("33% (2 of 6)")


def test_a_run_that_found_it_and_lost_it_again_has_reached_it_and_does_not_count(tmp_path):
    found = [a_trial(seed, (0.0, 1.0, 0.0)) for seed in range(6)]
    text = ladder.report(a_phase(tmp_path), found)
    method, = (r for r in rows_of(section(text, "## The reward ladder")) if r["Learner"] == ladder.METHOD)
    assert method["Wanted one was once the favorite"] == "6 of 6" and method["PrefRate"].startswith("0% (0 of 6)")


@pytest.mark.parametrize("ended", [{"slipped": True}, {"J": TOP - 6.1}, {"J": math.nan}])
def test_a_run_that_ended_below_the_band_is_named_and_does_not_count(tmp_path, ended):
    found = [a_trial(seed, (1.0,)) for seed in range(5)] + [a_trial(5, (1.0,), **ended)]
    text = ladder.report(a_phase(tmp_path), found)
    method, = (r for r in rows_of(section(text, "## The reward ladder")) if r["Learner"] == ladder.METHOD)
    assert method["PrefRate"].startswith("83% (5 of 6)")
    lost, = rows_of(section(text, "## Runs that are missing or do not count"))
    assert lost["Ended below the band"] == f"{ladder.METHOD} (seed 5)" and lost["Never started"] == "-"
    assert "1 finished run ended below the band" in text
    broken = math.isnan(ended.get("J", 0))
    assert (f"Left out, as a return is not a number: walker, rung 1, seed 5, {ladder.METHOD}." in text) is broken


def test_a_return_at_the_lower_edge_of_the_band_is_inside(tmp_path):
    text = ladder.report(a_phase(tmp_path), [a_trial(seed, (1.0,), J=TOP - 6.0) for seed in range(6)])
    assert "100% (6 of 6)" in text


def test_missing_and_unfinished_runs_are_named(tmp_path):
    phase = a_phase(tmp_path, [ladder.METHOD, "no push"])
    found = [a_trial(0), a_trial(1), a_trial(2, finished=False), a_trial(0, arm="no push")]
    lost, = rows_of(section(ladder.report(phase, found), "## Runs that are missing or do not count"))
    assert lost["Never started"] == f"{ladder.METHOD} (seeds 3, 4, 5); no push (seeds 1, 2, 3, 4, 5)"
    assert lost["Not finished"] == f"{ladder.METHOD} (seed 2)"


def test_a_plain_learner_that_was_not_measured_is_named_too(tmp_path):
    phase = a_phase(tmp_path, plain=2)
    plain_runs(phase, "ppo", [1.0, 1.0], torso_height=None)  # measured before that was added
    text = ladder.report(phase, [])
    lost, = rows_of(section(text, "## Runs that are missing or do not count"))
    assert "FPO++ (all 2)" in lost["Never started"] and lost["Hidden utility not known"] == "PPO (all 2)"


def test_the_controls_each_have_a_row_also_without_runs(tmp_path):
    phase = a_phase(tmp_path, [ladder.METHOD, "no gate", "coin"])
    found = [a_trial(seed, (0.0, 1.0)) for seed in range(6)]
    found += [a_trial(seed, (1.0, 0.0), arm="coin", J=TOP - 3, rho=2.0, realized_radius=5.0) for seed in range(6)]
    controls = rows_of(section(ladder.report(phase, found), "## The controls"))
    assert [r["Arm"] for r in controls] == [ladder.METHOD, "no gate", "coin"]
    assert controls[1]["PrefRate"] == "no run yet, 6 missing" and controls[1]["Judge's calls"] == "-"
    coin = controls[2]
    assert coin["PrefRate"].startswith("0% (0 of 6)") and coin["Return shortfall"].startswith("0.50")
    assert coin["Scheduled radius"].startswith("2.00") and coin["Realized radius"].startswith("5.00")


def test_a_task_without_controls_is_left_out_of_their_tables_and_of_the_claims(tmp_path):
    phase = a_phase(tmp_path, [ladder.METHOD, "undirected"])
    method, control = ({"arms": [arm], "tasks": {"walker": {"seeds": 6, "rungs": rungs}}}
                       for arm, rungs in ((ladder.METHOD, [1, 2]), ("undirected", [1])))
    phase.config["groups"] = {"method": method, "controls": control}
    found = [a_trial(seed, (0.0, 1.0), cell=("walker", rung)) for seed in range(6) for rung in (1, 2)]
    found += [a_trial(seed, (0.0,) * 5 + (1.0,), arm="undirected") for seed in range(6)]
    text = ladder.report(phase, found)
    assert "walker, rung 2" not in section(text, "## The controls")
    sentence, rows = claim(text, "Direction")
    assert sentence == "**The claim held on walker, rung 1.**"
    assert {r["Task"] for r in rows} == {"walker, rung 1"}


def test_the_sweep_has_the_method_and_immediate_commitment_at_every_accuracy(tmp_path):
    at_once = {"rule": {"commitment": "immediate"}}
    arms = {ladder.METHOD: made(), "immediate commitment": made(**at_once), "coin": made(p=0.5),
            "p = 0.6": made(p=0.6), "immediate commitment, p = 0.6": made(**at_once, p=0.6)}
    found = [a_trial(seed, (float(seed < 3),), arm="p = 0.6") for seed in range(6)]
    found += [a_trial(seed, (1.0,)) for seed in range(6)]
    swept = rows_of(section(ladder.report(a_phase(tmp_path, arms), found), "## How right the judge has to be"))
    assert [list(r)[2:-1] for r in swept] == [["p = 0.85", "p = 0.6", "p = 0.5"]] * 2
    gradual, immediate = swept
    assert gradual["p = 0.85"].startswith("100% (6 of 6)") and gradual["p = 0.6"].startswith("50% (3 of 6)")
    assert immediate["p = 0.6"] == "no run yet, 6 missing" and immediate["p = 0.5"] == "-"  # there is no such arm
    last = "At p = 0.6 against 0.85"  # the coin has no counterpart for immediate commitment
    assert gradual[last] == immediate[last] == "cannot be told"
    found = [a_trial(t.job.seed, (float(t.job.learner == ladder.METHOD),), arm=t.job.learner) for t in found]
    gradual, _ = rows_of(section(ladder.report(a_phase(tmp_path, arms), found), "## How right the judge has to be"))
    assert gradual[last] == "lower"


# The sweep of the radius


def made(**changes):
    return {**EVERYTHING, "changes": changes}


RADII = {ladder.METHOD: made(), "rho_max = 3": made(rho_max=3.0), "n0 = 8": made(rule={"n0": 8.0}),
         "constant radius, rho_min": made(rule={"radius": "rho_min"}), "coin": made(p=0.5),
         "both": made(p=0.5, rho_max=3.0)}


def test_the_radius_has_a_table_with_the_three_numbers_of_every_arm_and_the_constant_radii(tmp_path):
    found = [a_trial(seed, (0.0, 1.0)) for seed in range(6)]
    found += [a_trial(seed, (0.0, 0.0), arm="rho_max = 3", rho=2.0) for seed in range(6)]
    rows = rows_of(section(ladder.report(a_phase(tmp_path, RADII), found), "## The schedule of the radius"))
    # The other arms change something else, or something else too.
    assert [r["Arm"] for r in rows] == [ladder.METHOD, "rho_max = 3", "n0 = 8", "constant radius, rho_min"]
    assert [(r["rho_max"], r["rho_min"], r["n_0"]) for r in rows] == [
        ("6.67", "1", "4"), ("3", "1", "4"), ("6.67", "1", "8"), ("6.67", "1", "4")]
    method, narrow, patient, _ = rows
    assert method["PrefRate"].startswith("100% (6 of 6)") and method["PrefRate against the method"] == "-"
    assert method["Rounds until the wanted one"].startswith("2") and method["Scheduled radius"].startswith("3.00")
    assert narrow["PrefRate against the method"] == "lower" and narrow["Scheduled radius"].startswith("2.00")
    assert narrow["Rounds until the wanted one"].startswith("never")
    assert patient["PrefRate"] == "no run yet, 6 missing"
    assert patient["PrefRate against the method"] == "cannot be told"


def test_without_a_sweep_of_the_radius_the_report_says_so(tmp_path):
    text = section(ladder.report(a_phase(tmp_path, [ladder.METHOD, "no push"]), []), "## The schedule of the radius")
    assert "does not sweep the radius" in text and rows_of(text) == []


# The version in which nothing is acceptable

UNACCEPTABLE = "nothing acceptable"


def stopping(tmp_path, accepted, finished=6, cells=("walker",), **more):
    """A phase with the method and this version, and its runs. `accepted` says of each whether it took something."""
    arms = {ladder.METHOD: made(), UNACCEPTABLE: made(utility_stretch=3.0)}
    phase = a_phase(tmp_path, arms, {"walker": [1], "point_mass": None} if len(cells) > 1 else None)
    found = [a_trial(seed, (0.0, 1.0)) for seed in range(6)]
    for seed, took in enumerate(accepted):
        run = a_trial(seed, (0.1, 0.3), arm=UNACCEPTABLE, finished=seed < finished, **more)
        if run.outcome:
            run.outcome["result"].update(acceptable=took, ybar=0.6 if took else 0.3,
                                         stop="confident" if took else "simulation budget")
        found.append(run)
    return phase, found


def test_honest_failures_are_counted_against_false_acceptances(tmp_path):
    text = ladder.report(*stopping(tmp_path, [False] * 5 + [True]))
    part = section(text, "## When nothing is acceptable")
    version, method = rows_of(part)
    assert version["Arm"] == UNACCEPTABLE and method["Arm"] == ladder.METHOD
    assert version["Stopped without accepting"].startswith("83% (5 of 6)")
    assert version["Accepted one"].startswith("17% (1 of 6)")
    assert version["Mean grade at the end"].startswith("0.30") and version["Highest hidden utility seen"] == "0.30"
    assert method["Accepted one"].startswith("100% (6 of 6)")
    said = "walker, rung 1: 5 honest failures and 1 false acceptance in 6 finished runs."
    assert said in part and said in text[: text.index("## How to read the numbers")]


def test_a_run_of_that_version_that_is_not_finished_is_neither(tmp_path):
    phase, found = stopping(tmp_path, [False] * 4, finished=3)
    text = ladder.report(phase, found)
    assert "walker, rung 1: 3 honest failures and 0 false acceptances in 3 finished runs. 3 runs are missing." in text
    lost, = rows_of(section(text, "## Runs that are missing or do not count"))
    assert f"{UNACCEPTABLE} (seed 3)" in lost["Not finished"]
    assert f"{UNACCEPTABLE} (seeds 4, 5)" in lost["Never started"]
    assert "2 planned runs were never started, 1 is not finished" in text
    nothing = ladder.report(*stopping(tmp_path, []))
    assert "walker, rung 1: no run has finished yet. 6 runs are missing." in nothing


def test_the_runs_of_that_version_are_in_no_prefrate(tmp_path):
    phase, found = stopping(tmp_path, [False] * 6)
    with_them, without = (ladder.report(phase, runs) for runs in (found, found[:6]))
    data = ladder.gather(phase, found)
    assert data.arm(CELL, UNACCEPTABLE) is None and not any(name == UNACCEPTABLE for _, name in data.runs)
    with pytest.raises(ValueError, match=UNACCEPTABLE):
        ladder.prefrate(data, data.unacceptable[CELL, UNACCEPTABLE])
    for text in (with_them, without):
        for row in rows_of(text):
            assert "PrefRate" not in row or UNACCEPTABLE not in row.values()
    for title in ("## The reward ladder", "## The controls", "## How right the judge has to be", "## The four claims",
                  "## The schedule of the radius", "## The search, round by round"):
        assert section(with_them, title) == section(without, title)


def test_the_report_warns_if_something_acceptable_could_be_attained_after_all(tmp_path):
    good = ladder.report(*stopping(tmp_path, [False] * 6))
    assert "could be attained" not in good
    bad = ladder.report(*stopping(tmp_path, [True] * 6, log=[entry(0, 0.55)]))
    assert "**On walker, rung 1 a behavior with a hidden utility of 0.55 could be attained after all" in bad


def test_a_phase_without_that_version_says_so(tmp_path):
    text = ladder.report(a_phase(tmp_path), [a_trial(seed) for seed in range(6)])
    assert "has no such version" in section(text, "## When nothing is acceptable")
    assert "honest failure" not in text[: text.index("## How to read the numbers")]


# The claims


def claim(text, name):
    """The sentence under the claim and its table."""
    part = section(text, f"### {name}")
    return next(line for line in part.splitlines() if line.startswith("**")), rows_of(part)


def test_repulsion_holds_if_more_behaviors_are_held_for_less_than_the_allowance(tmp_path):
    phase = a_phase(tmp_path, [ladder.METHOD, "no push"])
    on = [a_trial(seed, behaviors=2) for seed in range(6)]
    off = [a_trial(seed, arm="no push", behaviors=1, beta=0.0) for seed in range(6)]  # as it is logged there
    sentence, rows = claim(ladder.report(phase, on + off), "Repulsion")
    assert sentence == "**The claim held on walker, rung 1.**"
    # With beta = 60 and two labels the allowance is 60, and the challenger landed 30 below.
    assert rows[0]["Given up while exploring"].startswith("0.50") and rows[0]["Behaviors held"].startswith("2.00")
    assert rows[1]["Given up while exploring"].startswith("0.50")  # of what the push would have allowed
    assert claim(ladder.report(phase, off + on[:5]), "Repulsion")[0] == (
        "**It cannot be told on walker, rung 1 (runs are missing).**")
    dear = [a_trial(seed, behaviors=2, landed={"J": [TOP, TOP - 90]}) for seed in range(6)]
    assert "did not hold on walker, rung 1" in claim(ladder.report(phase, dear + off), "Repulsion")[0]
    alike = [a_trial(seed, behaviors=1) for seed in range(6)]
    assert "cannot be told on walker, rung 1 (the intervals overlap)" in claim(
        ladder.report(phase, alike + off), "Repulsion")[0]


def compared(votes, n=10, better="1"):
    """Rounds with one verdict each, about a rival that is better although it earns less."""
    worse = {"1": "0", "0": "1"}[better]
    return [entry(i, 0.0, votes={"1": votes}, utility={better: 0.9, worse: 0.1}) for i in range(n)]


def test_selection_is_about_verdicts_against_the_coin_and_the_return(tmp_path):
    phase = a_phase(tmp_path, [ladder.METHOD, "coin", "oracle"])
    found = [a_trial(seed, log=compared(4)) for seed in range(6)]
    found += [a_trial(seed, arm="coin", log=compared(2)) for seed in range(6)]
    found += [a_trial(seed, arm="oracle", log=compared(4)) for seed in range(6)]
    text = ladder.report(phase, found)
    sentence, rows = claim(text, "Selection")
    assert "held on walker, rung 1" in sentence
    method, coin, oracle, *by_distance = rows
    assert method["Verdicts"] == "60" and method["Named the better one"].startswith("100% (60 of 60)")
    assert coin["Named the better one"].startswith("0% (0 of 60)") and coin["Draws"] == "60"
    assert coin["One answer alone"].startswith("50%") and method["Return alone"].startswith("0% (0 of 60)")
    # All of them were 3 delta apart.
    assert [r["Verdicts"] for r in by_distance] == ["0", "60", "0"]
    assert "cannot show" in section(text, "### Selection")  # this judge errs as often on near pairs as on far ones


def test_verdicts_on_two_behaviors_that_are_equally_good_are_counted_apart(tmp_path):
    log = [entry(0, 0.0, votes={"1": 4}, utility={"0": 1.0, "1": 1.0})]
    _, rows = claim(ladder.report(a_phase(tmp_path, [ladder.METHOD, "coin"]), [a_trial(0, log=log)]), "Selection")
    assert rows[0]["Verdicts"] == "0" and rows[0]["Equally good"] == "1"


def test_direction_holds_if_the_wanted_behavior_comes_sooner_than_on_the_undirected_ring(tmp_path):
    phase = a_phase(tmp_path, [ladder.METHOD, "undirected", "no scout", "random direction"])
    soon = [a_trial(seed, (0.0, 1.0)) for seed in range(6)]
    late = [a_trial(seed, (0.0,) * 5 + (1.0,), arm="undirected") for seed in range(6)]
    never = [a_trial(seed, (0.0,) * 6, arm="undirected") for seed in range(6)]
    sentence, rows = claim(ladder.report(phase, soon + late), "Direction")
    assert sentence == "**The claim held on walker, rung 1.**" and len(rows) == 4
    assert "held on walker" in claim(ladder.report(phase, soon + never), "Direction")[0]
    swapped = [a_trial(seed, (0.0,) * 5 + (1.0,)) for seed in range(6)]
    swapped += [a_trial(seed, (0.0, 1.0), arm="undirected") for seed in range(6)]
    assert "did not hold on walker, rung 1" in claim(ladder.report(phase, swapped), "Direction")[0]


def test_commitment_is_about_immediate_commitment_and_the_cost_of_choosing_last(tmp_path):
    arms = [ladder.METHOD, "immediate commitment", "choose last"]
    phase = a_phase(tmp_path, arms, seeds=20)
    gradual = [a_trial(seed, (0.0, 1.0)) for seed in range(20)]
    at_once = [a_trial(seed, (0.0, float(seed < 4)), arm=arms[1]) for seed in range(20)]
    last = [a_trial(seed, (0.0,) * 9 + (1.0,), arm=arms[2]) for seed in range(20)]
    sentence, rows = claim(ladder.report(phase, gradual + at_once + last), "Commitment")
    assert sentence == "**The claim held on walker, rung 1.**"
    assert rows[2]["Million steps"].startswith("0.0105") and rows[1]["PrefRate"].startswith("20% (4 of 20)")
    cheap = [a_trial(seed, (1.0,), arm=arms[2]) for seed in range(20)]  # then nothing is gained by committing
    assert "did not hold" in claim(ladder.report(phase, gradual + at_once + cheap), "Commitment")[0]


def test_a_claim_without_its_control_says_so(tmp_path):
    sentence, _ = claim(ladder.report(a_phase(tmp_path), [a_trial(seed) for seed in range(6)]), "Direction")
    assert sentence == "**It cannot be told, as no control for it is planned.**"
    phase = a_phase(tmp_path, [ladder.METHOD, "choose last"])  # and here one of two is there
    sentence, _ = claim(ladder.report(phase, [a_trial(seed) for seed in range(6)]), "Commitment")
    assert sentence == "**It cannot be told on walker, rung 1 (`immediate commitment` is not planned there).**"


def test_the_point_mass_is_shown_and_never_called_a_result(tmp_path):
    phase = a_phase(tmp_path, [ladder.METHOD, "undirected"], {"point_mass": None})
    cell, scene = ("point_mass", None), {"routes": {"left": 60, "right": 4}, "clearance": 0.5, "solved": 1.0}
    found = [a_trial(seed, (0.0, 1.0), cell=cell, measured=scene) for seed in range(6)]
    found += [a_trial(seed, (0.0,) * 5 + (1.0,), arm="undirected", cell=cell, measured=scene) for seed in range(6)]
    text = ladder.report(phase, found)
    assert "held on" not in text
    assert claim(text, "Direction")[0] == ("**It cannot be told, as no task here counts as a result. The point mass is "
                                           "only a check, and there it held.**")
    row, = (r for r in rows_of(section(text, "## The reward ladder")) if r["Learner"] == ladder.METHOD)
    assert row["Routes"] == "left 6" and row["Closest to the fragile item (m)"].startswith("0.50")


# Round by round


def test_the_radius_stands_beside_the_scheduled_one_and_only_runs_that_got_there_count(tmp_path):
    long = [entry(0, 0.0, rho=6.0, realized_radius=4.0, votes={"1": 4}),
            entry(1, 0.0, rho=5.0, realized_radius=None, accuracy=0.8, eta=0.4, cosine=0.9)]
    short = [entry(0, 0.0, rho=6.0, realized_radius=2.0)]
    text = ladder.report(a_phase(tmp_path), [a_trial(0, log=long), a_trial(1, log=short)])
    first, second = rows_of(section(text, "## The search, round by round"))
    assert first["Runs"] == "2" and second["Runs"] == "1"
    assert first["After exploring"] == "not recorded"  # as it was in logs from before Phase 6
    assert first["Scheduled radius"] == "6.00 (6.00 to 6.00)" and first["Realized radius"] == "3.00 (2.00 to 4.00)"
    assert first["Accuracy of the direction model"] == "no verdict yet"
    assert second["Realized radius"] == "not recorded"
    assert second["Accuracy of the direction model"].startswith("0.80") and second["Directedness"].startswith("0.40")


# Logs as rounds.py writes them


class State(typing.NamedTuple):
    params: dict
    normalizer: object
    label: object
    memory: object


class Idle:
    """A trainer that learns nothing. rounds.Run needs no more of one than this."""

    def __init__(self, d, K=3):
        self.config = types.SimpleNamespace(steps_per_iteration=100, episode_length=10, separate=False)
        self.bonus, self.generator = types.SimpleNamespace(scale=np.ones(d)), None
        self.K, self.d = K, d

    def start(self, seed, shares):
        label = jnp.zeros((self.K, 2))
        memory = spacing.Memory(None, jnp.zeros((self.K, self.d)), jnp.zeros(self.K))
        params = {"policy": jnp.zeros(1), "policy_label": label, "critic_label": label}
        return State(params, None, jnp.zeros(4, int), memory)

    def iterate(self, state, shares, push):
        return state


SETTINGS = rounds.Settings(
    K=3, epsilon=6.0, delta=1.0, rho_min=1.0, rho_max=6.0, e_max=60.0, I_e=1, I_s=1, I_final=1, N_land=2, N_eval=2,
    M=4, tries=1, n0=4.0, alpha=0.25, w_max=0.75, n_reset=3, Q=400, c_stop=0.6, y_stop=0.5, eta_max=0.8, L_min=4,
    strength=1.0, means_rate=0.2, recycle_noise=0.1, simulation_budget=10**9)


def made_up_run(folder, places, returns=(TOP, TOP, TOP), seed=0, d=12, **changes):
    """A whole run of rounds.py. `places` has a row per round: where every label was measured along the first entry."""
    folder.mkdir(parents=True, exist_ok=True)
    a_round, closing, last = 2 * 100 + 3 * (2 + 2) * 10, 100, 2 * 10
    settings = dataclasses.replace(SETTINGS, **{"simulation_budget": len(places) * a_round + closing + last, **changes})
    asked = itertools.count()
    seen = {}

    def evaluate(state, key, episodes, labels):
        row = places[min(next(asked) // 2, len(places) - 1)]  # once where exploring ended and once at the round's end
        z = np.zeros((len(row), d))
        z[:, 0], z[:, 1] = np.array(row, float) * d**0.5, np.arange(len(row)) * 0.1
        J = np.array(returns, float)[list(labels)]
        return rounds.Measured(J, np.full(len(J), 0.1), z[list(labels)], np.full(len(J), 0.1), [None] * len(J))

    def clip(state, k, measured):
        seen["z"] = measured.z if measured else seen["z"]
        return rounds.Clip(float(np.clip(0.5 + seen["z"][k, 0] / d**0.5 / 8, 0, 1)))
    wanted = np.array([5 * d**0.5] + [0.0] * (d - 1))
    run = rounds.Run(Idle(d), evaluate, clip, judge.SimulatedJudge(1.0, seed), settings, seed, folder, wanted)
    run.run()
    return folder


def test_every_field_is_read_from_a_log_that_rounds_wrote(tmp_path):
    # Favorites at 0 and then at 3. The hidden utility grows along the line and passes 1/2 at 0.
    places = [[-1, 3, -3], [-1, 3, -3], [-1, 3, -2], [-1, 3, 5]]
    folder = made_up_run(tmp_path / "run", places)
    result, log = json.loads((folder / "result.json").read_text()), trials._log(folder)
    settings = json.loads((folder / "settings.json").read_text())
    trial = a_trial(0, log=log, final=1.0)._replace(settings=settings)
    trial.outcome["result"] = result
    assert ladder.first_reached(trial, 0.5).rounds == 1 and log[0]["by"] == "judge"
    verdicts = ladder.verdicts(trial)
    assert len(verdicts) == sum(len(e["votes"]) for e in log) >= 5
    assert all(None not in v for v in verdicts)
    assert all(v.votes == (4 if v.rival > v.favorite else 0) for v in verdicts)  # the oracle is never wrong
    assert verdicts[0].distance == pytest.approx(4, abs=0.1)
    text = ladder.report(a_phase(tmp_path, seeds=1), [trial])
    by_round = rows_of(section(text, "## The search, round by round"))
    assert len(by_round) == len(log) and by_round[0]["Realized radius"].startswith("4.00")
    assert by_round[0]["After exploring"].startswith("4.00")
    assert not any("not recorded" in r.values() for r in by_round)
    # Every verdict says that farther along the line is better, and that is where the wanted behavior is.
    assert by_round[0]["Cosine with the true direction"] == "no verdict yet"
    assert float(by_round[1]["Cosine with the true direction"].split()[0]) > 0.9
    # What the log says in two ways is the same.
    said = [v for e in log for v in e["verdicts"]]
    assert [(v["utility_of_rival"], v["utility_of_favorite"], v["votes"]) for v in said] == [
        (v.rival, v.favorite, v.votes) for v in verdicts]
    for e in log:
        told = {k: x for k, x in e.items() if k != "favorite_is_wanted"}
        assert ladder.wanted_is_favorite(told, 0.5) == e["favorite_is_wanted"] == ladder.wanted_is_favorite(e, 0.5)


@pytest.mark.skipif(not (CONFIGS / "phase_6.yaml").exists(), reason="the config of Phase 6 is not written yet")
def test_every_arm_that_the_report_looks_for_is_in_the_shipped_config():
    phase = trials.read(CONFIGS / "phase_6.yaml")
    assert [name for name in ladder.CONTROLS if ladder.arm_called(phase, name) is None] == []
    groups = phase.config["groups"]
    assert set(ladder.radius_arms(phase)) == set(groups["radius"]["arms"])
    assert [arm for arm in phase.config["arms"] if ladder.is_another_task(phase, arm)] == groups["unacceptable"]["arms"]


def test_a_plain_learner_with_fewer_seeds_lacks_none(tmp_path):
    # The census has 10 and not 20 runs of FPO++ on the quadruped. The other 10 were never planned.
    phase = a_phase(tmp_path, grid={"quadruped": [1], "walker": [1]}, plain=20)
    data = ladder.gather(phase, [])
    planned = {(cell[0], name): len(data.runs[cell, name].planned) for cell in data.cells
               for name in ladder.PLAIN.values()}
    few, plenty = ladder.PLAIN["fpopp"], ladder.PLAIN["ppo"]
    assert planned == {("quadruped", few): 10, ("quadruped", plenty): 20, ("walker", few): 20, ("walker", plenty): 20}
