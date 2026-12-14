"""Final policies are grouped by behavior, and a tie is read off the groups."""

import importlib.util
import json

import numpy as np
import pytest
import yaml

from tb_fpo import census, measure
from tb_fpo.runlog import REPO

DELTA = 1.0


def policies(*groups):
    """Each group is (count, position, return, spread) along one feature axis."""
    z = np.concatenate([np.full((n, 4), x) + 0.01 * np.arange(n)[:, None] for n, x, _, _ in groups])
    returns = np.concatenate([np.full(n, r) for n, _, r, _ in groups])
    return z, returns, np.concatenate([np.full(n, s) for n, _, _, s in groups])


def test_two_behaviors_with_equal_return_are_a_tie():
    z, returns, spread = policies((12, 0.0, 100.0, 0.1), (8, 3.0, 99.0, 0.1))
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert [(c.share, c.mean_return) for c in result.clusters] == [(0.6, 100.0), (0.4, 99.0)]
    assert result.tie


def test_a_behavior_that_earns_too_little_is_no_tie():
    z, returns, spread = policies((12, 0.0, 100.0, 0.1), (8, 3.0, 96.0, 0.1))
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert len(result.clusters) == 2 and not result.tie


def test_behaviors_closer_than_delta_count_as_one():
    z, returns, spread = policies((5, 0.0, 100.0, 0.1), (5, 0.8, 100.0, 0.1))
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert len(result.clusters) == 1 and not result.tie


def test_a_chain_of_small_steps_does_not_join_two_distant_behaviors():
    z, returns, spread = policies(*[(1, 0.6 * i, 100.0, 0.1) for i in range(8)])
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert len(result.clusters) > 1 and result.tie


def test_a_policy_that_mixes_behaviors_has_none():
    z, returns, spread = policies((10, 0.0, 100.0, 0.1), (5, 3.0, 100.0, 0.9))
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert len(result.clusters) == 1 and not result.tie
    assert result.mixed_share == pytest.approx(1 / 3)
    assert result.clusters[0].share == pytest.approx(2 / 3)  # of all seeds


def test_members_point_back_to_the_policies():
    z, returns, spread = policies((2, 3.0, 90.0, 0.1), (3, 0.0, 100.0, 0.1))
    clusters = census.count(z, returns, spread, DELTA, tolerance=0.03).clusters
    assert [sorted(c.members) for c in clusters] == [[2, 3, 4], [0, 1]]


def test_the_distance_is_the_root_mean_square_gap():
    # Four entries or one, the same gap in each gives the same distance.
    assert census.distance(np.zeros(4), np.full(4, 3.0)) == 3.0
    assert census.distance(np.zeros((2, 4)), np.array([2.0, 0.0, 0.0, 0.0])).tolist() == [1.0, 1.0]


@pytest.mark.parametrize("positions, with_the_first", [
    ((), []), ((5.0,), [True]), ((0.0, 0.8), [True, True]), ((0.0, 3.0, 0.1), [True, False, True])])
def test_groups_are_numbered_also_when_there_are_too_few_to_compare(positions, with_the_first):
    groups = census.group(np.array([[x] * 4 for x in positions]).reshape(-1, 4), DELTA)
    assert [g == groups[0] for g in groups] == with_the_first


def measured(learner, position, score, recovery, spread=0.1, n=1):
    return [{"learner": learner, "z": [position] * 4, "spread": spread, "return": score, "recovery": recovery}] * n


def test_the_report_gives_each_learners_share_of_every_behavior():
    rows = (measured("ppo", 0.0, 100.0, 0.5, n=3) + measured("ppo", 3.0, 99.0, 1.0, n=1)
            + measured("fpopp", 3.0, 99.0, 0.8, n=1) + measured("fpopp", 0.0, 100.0, 0.5, spread=0.9, n=1))
    text = census.report("walker, rung 1", rows, DELTA, tolerance=0.03)
    assert "Tie: **yes**" in text
    # The spread of the last policy is too large for it to have a behavior.
    assert "| A | 75% (3 of 4) | 0% (0 of 2) | 100.0 | 0.50 |" in text
    assert "| B | 25% (1 of 4) | 50% (1 of 2) | 99.0 | 0.90 |" in text
    assert "| no single behavior | 0% (0 of 4) | 50% (1 of 2) | 100.0 | 0.50 |" in text


def test_routes_are_counted_over_all_episodes_of_a_behavior():
    rows = [{"learner": "ppo", "z": [0.0] * 4, "spread": 0.1, "return": 1.0, "routes": r, "clearance": c}
            for r, c in (({"left": 4}, 0.3), ({"left": 3, "none": 1}, -0.1))]
    text = census.report("point_mass", rows, DELTA, tolerance=0.03)
    assert "Tie: **no**" in text and "left 88%, none 12%" in text
    assert "| -0.10 |" in text  # the closest any of them came


def test_equal_scores_of_policies_that_fail_the_task_are_not_called_a_tie():
    def rows(solved):
        return [{"learner": "ppo", "z": [x] * 4, "spread": 0.1, "return": 19.0, "routes": {"none": 4}, "clearance": 0.2,
                 "solved": solved} for x in (0.0, 0.0, 3.0)]
    failed, solved = (census.report("xarm_reach", rows(x), DELTA, tolerance=0.03) for x in (0.0, 1.0))
    assert "Tie: **no**, no behavior solves the task" in failed and "| 0% | none 100% |" in failed
    assert "Tie: **yes**" in solved and "| 100% | none 100% |" in solved


def test_the_report_also_says_what_the_first_measurement_would_have_found():
    # With the start of the episodes included, every policy here looks mixed.
    rows = [{**r, "whole_episode": {"z": r["z"], "spread": 0.9}}
            for r in measured("ppo", 0.0, 100.0, 0.5, n=3) + measured("ppo", 3.0, 99.0, 1.0, n=2)]
    text = census.report("walker, rung 3", rows, DELTA, tolerance=0.03, whole_delta=DELTA)
    assert "Tie: **yes**" in text
    assert "With the first steps included: no tie, 0 behaviors, 100% of policies with no single behavior." in text


def test_the_report_also_says_what_was_found_before_the_leading_foot_counted():
    # Two policies that differ in nothing but the foot that leads.
    rows = [{**r, "without_side": {"z": [0.0] * 3, "spread": 0.1}, "whole_episode": {"z": [0.0] * 3, "spread": 0.9}}
            for r in measured("ppo", 0.0, 100.0, 0.5, n=3) + measured("ppo", 3.0, 99.0, 1.0, n=2)]
    text = census.report("walker, rung 3", rows, DELTA, tolerance=0.03, whole_delta=DELTA, without_side_delta=DELTA)
    assert "Tie: **yes**" in text
    assert "Without the entry for which foot leads: no tie, 1 behaviors, 0% of policies with no single" in text
    assert "With the first steps included: no tie, 0 behaviors, 100% of policies with no single behavior." in text


def test_the_report_shows_how_much_a_behavior_limps_and_how_high_it_holds_the_torso():
    rows = [{**r, "limp": limp, "torso_height": 1.2} for limp in (0.1, 0.6) for r in measured("ppo", 0.0, 100.0, 0.5)]
    text = census.report("walker, rung 3", rows, DELTA, tolerance=0.03)
    assert "| Limp (0 to 1) | Torso height (m) |" in text and "| 0.35 | 1.20 |" in text


@pytest.mark.parametrize("order", [1, -1])
def test_policies_measured_in_different_ways_do_not_share_a_table(order):
    # Whichever comes first, the column must not just be missing.
    old = measured("ppo", 0.0, 100.0, 0.5, n=3)
    rows = (old + [{**r, "limp": 0.1} for r in measured("fpopp", 0.0, 100.0, 0.5, n=2)])[::order]
    with pytest.raises(ValueError, match="walker, rung 3: 3 of 5 policies were measured without limp"):
        census.report("walker, rung 3", rows, DELTA, tolerance=0.03)


def test_the_census_config_says_how_long_a_stride_may_take():
    config = yaml.safe_load((REPO / "configs/census.yaml").read_text())
    assert 1.1 < config["stride"] < config["recovery"]["within"]  # the longest one seen took 1.1 s


def phase_2():
    spec = importlib.util.spec_from_file_location("phase_2", REPO / "scripts/phase_2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_result_that_lacks_a_quantity_is_measured_again(tmp_path, monkeypatch):
    script = phase_2()
    full = {**dict.fromkeys(measure.quantities("walker", whole=True), 0), "z": [0.0] * 12}
    stored = {"complete": full, "old": {k: v for k, v in full.items() if k != "limp"}, "none": None, "spare": None,
              "no_whole": {k: v for k, v in full.items() if k != "whole_episode"},
              "short_z": {**full, "z": [0.0] * 11}}
    for i, (name, result) in enumerate(stored.items()):
        (tmp_path / name).mkdir()
        job = {"task": "walker", "rung": 3, "learner": "ppo", "seed": 99 if name == "spare" else i}
        (tmp_path / name / "result.json").write_text(json.dumps({"job": job}))
        if result is not None:
            (tmp_path / name / "measure.json").write_text(json.dumps(result))
    monkeypatch.setattr(script.tasks, "load", lambda *args: None)
    monkeypatch.setattr(script.experiment, "restore", lambda path: path.parent.name)
    monkeypatch.setattr(script.measure, "measurer", lambda *args: lambda params, key: {**full, "return": params})
    plan = {"tasks": {"walker": {"learners": {"ppo": {"episode_length": 10}}}}}
    script.measure_missing({"seeds": 20, "start_seed": 0}, plan, tmp_path, {"walker": np.ones(12)}, {"walker": 0},
                           {"walker": 1})
    after = {p.parent.name: json.loads(p.read_text())["return"] for p in tmp_path.glob("*/measure.json")}
    assert after == {"complete": 0, "old": "old", "none": "none", "no_whole": "no_whole", "short_z": "short_z"}


def test_a_learner_can_have_fewer_seeds_on_one_task():
    config = {"seeds": 20, "fewer_seeds": {"quadruped": {"fpopp": 10}}}
    assert census.seeds(config, "quadruped", "fpopp") == 10
    assert census.seeds(config, "quadruped", "ppo") == census.seeds(config, "walker", "fpopp") == 20
    assert census.seeds({"seeds": 20}, "quadruped", "fpopp") == 20
    assert census.seeds({**config, "seeds": 5}, "quadruped", "fpopp") == 5  # never more than the others


def test_only_fpopp_on_the_quadruped_has_ten_seeds_and_all_else_has_twenty():
    config, plan = (yaml.safe_load((REPO / "configs" / name).read_text()) for name in ("census.yaml", "phase_1.yaml"))
    planned, count = phase_2().planned(config, plan), {}
    for job in planned:
        count.setdefault(job[:3], []).append(job.seed)
    few = {("quadruped", rung, "fpopp") for rung in (1, 2, 3)}
    assert few < count.keys()
    assert all(seeds == list(range(10 if cell in few else 20)) for cell, seeds in count.items())
    assert {job.learner for job in phase_2().planned(config, plan, "ppo")} == {"ppo"}


def test_a_run_beyond_a_learners_seeds_is_not_in_the_report(tmp_path):
    # Such a run would count in the shares although it was never planned.
    config = {"seeds": 3, "fewer_seeds": {"walker": {"fpopp": 1}}, "episodes": 64, "tolerance": 0.03,
              "delta": {"walker": DELTA}, "whole_episode": {"delta": {}}, "without_side": {"delta": {}}}
    plan = {"tasks": {"walker": {"rungs": [1], "learners": {"ppo": {}, "fpopp": {}}}}}
    for learner in ("ppo", "fpopp"):
        for seed, row in enumerate(measured(learner, 0.0, 100.0, 0.5, n=3)):
            folder = tmp_path / f"{learner}{seed}"
            folder.mkdir()
            job = {"task": "walker", "rung": 1, "learner": learner, "seed": seed}
            (folder / "result.json").write_text(json.dumps({"job": job}))
            (folder / "measure.json").write_text(json.dumps({k: v for k, v in row.items() if k != "learner"},
                                                            default=lambda x: x.tolist()))
    phase_2().write_report(tmp_path / "report.md", config, plan, tmp_path)
    text = (tmp_path / "report.md").read_text()
    assert "Policies measured: 4 of 4." in text
    assert "(3 of 3) | 100% (1 of 1)" in text or "(1 of 1) | 100% (3 of 3)" in text
    assert "20" not in text.split("###")[0] and "only 1 for fpopp on walker" in text
