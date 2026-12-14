"""Phases 3 to 5: which runs there are, that they are skipped and continued, that the push can be switched off alone,
and their reports. All runs here are those of rounds.py on a toy task with made-up measurements."""

import dataclasses
import importlib.util
import itertools
import json
import math
import types
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from tb_fpo import experiment, features, fpopp, judge, rounds, spacing, trials
from tb_fpo.runlog import REPO
from test_rounds import SHORT, SMALL, Killed, leaves, make_trainer, same, scattered
from test_spacing import TwoWays

CONFIGS = REPO / "configs"
PHASES = ("phase_3", "phase_4", "phase_5")
NO_BEHAVIOR = math.inf
ON, OFF = {"push": True, "judge": False}, {"push": False, "judge": False}
# Nobody is recycled, as in Phases 3 and 4. delta is 1, so that distances and numbers of delta are the same.
RULE = dataclasses.replace(SHORT, n_reset=1000)


def job(arm="push on", seed=0, task="point_mass", rung=None):
    return experiment.Job(task, rung, arm, seed)


def script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def with_returns(phase, value=200.0):
    """The owner fills these in after Phase 2."""
    everywhere = {task: {r: value for r in top} if isinstance(top, dict) else value
                  for task, top in phase.files.config["reference_return"].items()}
    return phase._replace(files=phase.files._replace(config={**phase.files.config, "reference_return": everywhere}))


@pytest.fixture(scope="module")
def trainer():
    return make_trainer(SMALL)


@pytest.fixture
def phase(tmp_path):
    """The shipped settings with a small grid. The toy has no speed that a push could change."""
    found = with_returns(trials.read(CONFIGS / "phase_4.yaml", tmp_path / "runs"))
    cells = {k: {name: v for name, v in c.items() if name != "push"} for k, c in found.files.plan["tasks"].items()}
    config = {"seeds": [0, 1], "tasks": {"point_mass": None, "walker": [1]},
              "arms": {"push on": ON, "push off": OFF, "the method": {"push": True, "judge": True}}}
    return found._replace(config=config, files=found.files._replace(plan={**found.files.plan, "tasks": cells}))


def row(J, x, spread=0.1):
    """What one round measures: the return of every label, its place along one line, and its spread."""
    return np.array(J, float), np.array([[p, p] for p in x], float), np.array(np.broadcast_to(spread, len(J)), float)


def utility(x):
    """The hidden preference of the made-up runs: 0 at -4 and 1 at 4."""
    return float(np.clip(0.5 + x / 8, 0, 1))


def told(rows, then):
    """Measures what the list says, once where exploring ended and once at the end of a round. Then comes `then`."""
    asked = itertools.count()

    def evaluate(state, key, episodes, labels):
        i = next(asked) // 2
        if len(labels) > 1 and i >= len(rows):
            raise then
        J, z, spread = (x[list(labels)] for x in rows[min(i, len(rows) - 1)])
        return rounds.Measured(J, np.full(len(J), 0.1), z, spread, [None] * len(J))
    return evaluate


def budget(n, s=RULE):
    """Room for n rounds, the closing stage and the last measurement."""
    a_round = (s.I_e + s.I_s) * SMALL.steps_per_iteration + s.K * (s.N_land + s.N_eval) * SMALL.episode_length
    return n * a_round + s.I_final * SMALL.steps_per_iteration + s.N_eval * SMALL.episode_length


@pytest.fixture
def toy(trainer, phase, monkeypatch):
    """Puts the toy in place of the real tasks. `toy.evaluate` is what the next run measures with."""
    world = types.SimpleNamespace(evaluate=scattered, rule=dataclasses.replace(RULE, simulation_budget=budget(3)),
                                  asked=None, prepared=[])

    def prepare(files, task, rung, seed, folder, judge=None, strip=None):
        seen = {}

        def show(state, k, measured):
            seen["z"] = measured.z if measured else seen["z"]  # after the run only the policy is left
            return rounds.Clip(utility(seen["z"][k, 0]), measured={"recovery": 0.25})
        world.prepared.append(folder)
        # What the job's arm changes. All numbers are the toy's own.
        switches = {name: files.config["rule"][name] for name in (*rounds.CHOICES, "eta_max", "n0")}
        return rounds.Run(trainer, world.evaluate, show, judge or world.asked or rounds.SimulatedJudge(1.0, seed),
                          dataclasses.replace(world.rule, **switches), seed, folder)
    # It is called like the real one or not at all.
    monkeypatch.setattr(rounds, "prepare", mock.create_autospec(rounds.prepare, side_effect=prepare))
    monkeypatch.setattr(trials.tasks, "load", lambda task, rung=None: TwoWays())

    def make(a_job, rows, finished=True, **rule):
        world.evaluate = told(rows, then=Killed())
        world.rule = dataclasses.replace(RULE, simulation_budget=budget(len(rows) if finished else 10**6), **rule)
        if finished:
            return trials.run(phase, a_job)
        with pytest.raises(Killed):
            trials.run(phase, a_job)
    world.make = make
    return world


def the_report(name, phase):
    return script(name).report(phase, trials.collect(phase))


def cells_of(text, *starts):
    """The table rows that start with these cells."""
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]
    return [r for r in rows if r[: len(starts)] == list(starts)]


# The shipped configs


@pytest.mark.parametrize("name", PHASES)
def test_the_shipped_grid_can_be_described_once_the_reference_returns_are_known(name):
    shipped = trials.read(CONFIGS / f"{name}.yaml")
    phase, planned = with_returns(shipped), trials.jobs(shipped.config)
    assert len(planned) == len(set(planned)) > 0 and phase.name == name
    for j in planned:
        about = trials.described(phase, j)
        assert yaml.safe_load(yaml.safe_dump(about)) == about  # or a run could not be told from a changed one
        assert about["arm"] == shipped.config["arms"][j.learner]


def rounds_of(phase, task, rung):
    """How many rounds fit, and how many plain runs all of it costs."""
    s = rounds.settings(phase.files, task, rung)
    learner = fpopp.config_from_dict(phase.files.plan["tasks"][task]["learners"]["fpopp"])
    a_round = ((s.I_e + s.I_s) * learner.steps_per_iteration + s.K * (s.N_land + s.N_eval) * learner.episode_length)
    rest = s.I_final * learner.steps_per_iteration + s.N_eval * learner.episode_length
    return (s.simulation_budget - rest) // a_round, s.simulation_budget / learner.num_timesteps


@pytest.mark.parametrize("name, expected", [("phase_3", 10), ("phase_4", 20)])
def test_the_phases_without_a_judge_search_the_same_way_in_every_round(name, expected):
    phase = with_returns(trials.read(CONFIGS / f"{name}.yaml"))
    assert not any(arm["judge"] for arm in phase.config["arms"].values())
    for j in trials.jobs(phase.config):
        s = rounds.settings(phase.files, j.task, j.rung)
        assert rounds_of(phase, j.task, j.rung)[0] == expected
        assert s.w_max == 1 / s.K and s.n_reset > expected
        assert rounds_of(phase, j.task, j.rung)[0] * (s.M * (s.K - 1) + 1) <= s.Q  # never ends because of the judge


def test_phase_5_is_the_whole_method_as_rounds_yaml_has_it_and_takes_the_point_mass_first():
    phase = trials.read(CONFIGS / "phase_5.yaml")
    assert phase.files.config == rounds.read(CONFIGS / "rounds.yaml").config
    assert list(phase.config["arms"].values()) == [{"push": True, "judge": True}]
    order = [j.task for j in trials.jobs(phase.config)]
    assert order == sorted(order, key=["point_mass", "walker"].index) and len(set(order)) == 2


def test_a_change_to_a_number_that_does_not_exist_is_an_error(tmp_path):
    for name in ("rounds.yaml", "phase_1.yaml", "census.yaml", "feature_scales.yaml", "feature_scales.json"):
        (tmp_path / name).write_text((CONFIGS / name).read_text())
    for changes in ({"simulation_budged": 1.0}, {"rule": {"wmax": 1.0}}):
        (tmp_path / "phase_9.yaml").write_text(yaml.safe_dump({"rounds": "rounds.yaml", "changes": changes}))
        with pytest.raises(ValueError, match="simulation_budged|wmax"):
            trials.read(tmp_path / "phase_9.yaml")


def test_the_grid_goes_seed_by_seed_and_can_be_limited_to_one_task(phase):
    planned = trials.jobs(phase.config)
    assert len(planned) == 2 * 2 * 3 and [j.seed for j in planned] == [0] * 6 + [1] * 6
    assert {j.task for j in trials.jobs(phase.config, "walker")} == {"walker"}
    with pytest.raises(ValueError, match="wolker"):
        trials.jobs(phase.config, "wolker")


def test_a_group_can_name_its_seeds_or_say_how_many():
    config = {"arms": {"push on": ON}, "groups": {
        "some": {"arms": ["push on"], "tasks": {"point_mass": {"seeds": 2}}},
        "these": {"arms": ["push on"], "tasks": {"point_mass": {"seeds": [7, 100]}}}}}
    assert [j.seed for j in trials.jobs(config)] == [0, 1, 7, 100]


# The two parts that an arm can take out


def test_push_on_and_off_differ_in_nothing_but_the_push(toy, phase, trainer, monkeypatch):
    # With the same measurements everything that is decided is the same too. Only what training itself does with the
    # push may then differ, and that is where the running means come from.
    rows = [row([100, 100, 101], [0, 3, -3]), row([100, 104, 99], [0.2, 3, -3]), row([90, 104, 103], [0, 3, 6])]
    seen, iterate = [], trainer.iterate
    monkeypatch.setattr(trainer, "iterate", lambda *args: seen.append(args[1:]) or iterate(*args))
    for arm in ("push on", "push off"):
        toy.make(job(arm), rows)
    on, off = trials.collect(phase)
    half = len(seen) // 2
    assert half == 3 * (RULE.I_e + RULE.I_s)
    for (shares, push), (other_shares, other) in zip(seen[:half], seen[half:]):
        assert same((shares, push._replace(weight=0, means=0)), (other_shares, other._replace(weight=0, means=0)))
        assert float(push.weight.min()) > 0 and not np.asarray(other.weight).any()
    assert on.settings == off.settings  # the numbers. Which of the two it is stands in the arm
    for a, b in zip(on.log, off.log, strict=True):
        assert a.pop("seconds") and b.pop("seconds")
        # The log has the weights that were really used.
        assert [(e.pop("beta") > 0, e.pop("beta_epsilon") > 0) for e in (a, b)] == [(True, True), (False, False)]
        assert str(a) == str(b)  # as text, since the utility is not a number
    about = [trials.described(phase, job(arm)) for arm in ("push on", "push off")]
    for each, push in zip(about, (True, False)):
        assert each.pop("job") and each.pop("arm") and each["settings"].pop("push") is push
    assert about[0] == about[1]


def test_without_the_push_training_is_that_of_labels_alone():
    config = dataclasses.replace(SMALL, num_updates=2)
    recorder = features.Recorder(TwoWays(), lambda data: data)
    bonus = spacing.Bonus(features.Snapshots(2, 10), jnp.ones(2), config.labels, inform_critic=False)
    unpushed, plain = fpopp.Trainer(recorder, config, bonus), fpopp.Trainer(recorder, config)
    planned = rounds.plan(rounds.first(3, 2), dataclasses.replace(RULE, push=False), np.random.default_rng(0))
    push = spacing.explore(np.eye(3)[:, :2], np.zeros(3), 0, planned.rho, planned.beta, planned.beta_epsilon)
    a, b = unpushed.start(0), plain.start(0)
    for _ in range(3):
        a, b = unpushed.iterate(a, None, push), plain.iterate(b)
    for x, y in zip(leaves(a.params), leaves(b.params), strict=True):
        np.testing.assert_allclose(x, y, atol=1e-5)
    assert float(a.memory.count.sum()) > 0  # what the labels did is still seen


def test_without_a_judge_return_alone_chooses_the_favorite_and_nothing_is_asked(toy, phase):
    toy.make(job(), [row([100, 101.9, 100], [0, 3, -3]), row([100, 103, 100], [0, 3, -3]),
                     row([99, 90, 102.5], [0, 3, -3])])
    trial, = trials.collect(phase)
    # Tied with rivals it holds, then label 1 is ahead by more than epsilon, and then label 1 has slipped.
    assert [(e["installed"], e["by"]) for e in trial.log] == [(None, None), (1, "return"), (2, "return")]
    assert trial.log[0]["votes"] == {"1": None, "2": None}
    assert trial.outcome["result"]["calls"] == 0 and all(e["total_calls"] == 0 and e["y"] is None for e in trial.log)
    # Neither do the shares, the radius or the weight change, as nobody says that the favorite is good.
    assert {(e["x"], e["rho"], e["beta"]) for e in trial.log} == {(1.0, RULE.rho_max, RULE.e_max / 2)}
    assert math.isnan(trial.outcome["utility"])


def test_a_task_without_a_hidden_preference_can_run_without_a_judge_only(toy, phase):
    assert phase.files.config["utility"]["quadruped"] is None
    phase.runs.mkdir(parents=True)
    asked = lambda: rounds.prepare.call_args.args[0].config["utility"]["quadruped"]
    trials.prepare(phase, job("push on", task="quadruped", rung=1), phase.runs)
    assert asked() is not None
    trials.prepare(phase, job("the method", task="quadruped", rung=1), phase.runs)
    assert asked() is None  # which the real one refuses


def test_the_real_task_is_put_together_for_every_arm(phase, tmp_path):
    # Nothing is trained here. The walker stands in for a task whose hidden preference is not known yet.
    files = phase.files
    small = {**files.plan["tasks"]["walker"]["learners"]["fpopp"], "num_envs": 8, "batch_size": 8, "num_minibatches": 1}
    walker = {"learners": {"fpopp": small}, "push": {"dof": 1, "speed": 1.0, "every": 200}}
    cells = {**files.plan["tasks"], "walker": walker}
    phase = phase._replace(files=files._replace(
        plan={**files.plan, "tasks": cells}, config={**files.config, "utility": {"walker": None}}))
    made = {}
    for arm in ("push on", "push off"):
        (tmp_path / arm).mkdir()
        made[arm] = trials.prepare(phase, job(arm, task="walker", rung=1), tmp_path / arm)
    on, off = made.values()
    assert on.settings.push and off.settings == dataclasses.replace(on.settings, push=False)
    assert on.trainer.config == off.trainer.config
    assert isinstance(on.judge, trials.NoJudge) and isinstance(off.judge, trials.NoJudge)
    assert same(on.state, off.state)


# One run, and the grid


def test_a_finished_run_leaves_everything_next_to_its_outputs(toy, phase):
    toy.make(job(), [row([100, 100, 90], [0, 3, -3])] * 2)
    trial, = trials.collect(phase)
    assert (trial.folder / "config.yaml").exists() and trial.folder.parent == phase.runs
    record = json.loads((trial.folder / "run.json").read_text())
    assert record["seed"] == 0 and record["git_commit"] and "jax" in record["packages"]
    outcome = trial.outcome
    assert outcome["result"]["rounds"] == len(trial.log) == 2 and outcome["cpu_seconds"] > 0
    # The toy pays up to 1 for each of the point mass's 100 steps. It is neither pushed nor put on another floor.
    assert 0 < outcome["held_out"] <= 100 and outcome["push"] is outcome["friction"] is None
    assert outcome["other_seconds"] > 0
    assert outcome["measured"] is None  # nobody asks for it without a judge, and measuring it takes time


def test_the_policy_that_is_scored_in_the_end_is_the_final_one(toy, phase, trainer, monkeypatch):
    does, scored = lambda act: float(act(jnp.zeros((1, 1)), jax.random.PRNGKey(0))[0, 0]), []
    monkeypatch.setattr(trials, "disturbed", lambda phase, job, act_on: scored.append(does(act_on(TwoWays()))) or {})
    toy.make(job("the method"), [row([100, 90, 103], [0, 3, 4])] * 3, y_stop=0.0)
    trial, = trials.collect(phase)
    kept = rounds.load(trial.folder / "policy.pkl")
    final, first = (fpopp.policy(kept["params"], kept["normalizer"], trainer.config, TwoWays(), label=k)
                    for k in (2, 0))
    assert trial.outcome["result"]["favorite"] == 2
    assert scored == [pytest.approx(does(final))] and scored != [pytest.approx(does(first))]
    assert trial.outcome["utility"] == utility(4) and trial.outcome["measured"] == {"recovery": 0.25}


@pytest.fixture
def started(phase, monkeypatch):
    """The jobs that the grid starts. Each is run right here and not in a process of its own."""
    seen = []

    def start(command):
        assert command[1:4] == ["phase.py", "--config", "phase.yaml"] and command[4] == "--job"
        seen.append(experiment.Job(*json.loads(command[5])))
        try:
            trials.run(phase, seen[-1])
        except Killed:
            return types.SimpleNamespace(returncode=-15)
        except ArithmeticError:
            return types.SimpleNamespace(returncode=1)
        return types.SimpleNamespace(returncode=0)
    # Not subprocess.run itself, as git is called with it too.
    monkeypatch.setattr(trials, "subprocess", types.SimpleNamespace(run=start))
    return seen


def grid(phase, task="point_mass"):
    return trials.run_missing("phase.py", "phase.yaml", phase, task)


def test_finished_runs_are_skipped(toy, phase, started):
    planned = trials.jobs(phase.config, "point_mass")
    toy.make(planned[2], [row([100, 100, 90], [0, 3, -3])])
    before = (trials.started(phase)[planned[2]] / "outcome.json").read_text()
    toy.evaluate, toy.rule = scattered, dataclasses.replace(RULE, simulation_budget=budget(1))
    assert grid(phase) == [] and started == [j for j in planned if j != planned[2]]
    started.clear()
    assert grid(phase) == [] and started == []
    assert (trials.started(phase)[planned[2]] / "outcome.json").read_text() == before
    assert len(list(phase.runs.glob("*/outcome.json"))) == len(planned)


def test_an_interrupted_run_goes_on_and_ends_like_one_that_was_not(toy, phase, started, trainer, monkeypatch):
    toy.rule = dataclasses.replace(RULE, simulation_budget=budget(4))
    whole = phase._replace(runs=phase.runs.parent / "elsewhere" / "phase_4")
    trials.run(whole, job())
    phase.config.update(seeds=[0], arms={"push on": ON})
    with monkeypatch.context() as patch:
        calls, iterate = itertools.count(1), trainer.iterate

        def killed(*args):
            if next(calls) == 2 * 3 + 2:  # in the middle of the third round
                raise Killed
            return iterate(*args)
        patch.setattr(trainer, "iterate", killed)
        with pytest.raises(SystemExit, match="stopped"):
            grid(phase)
    partly, = trials.collect(phase)
    assert len(partly.log) == 2 and partly.outcome is None
    assert grid(phase) == [] and started == [job()] * 2
    after, (other,) = trials.collect(phase), trials.collect(whole)
    assert [t.folder for t in after] == [partly.folder] and toy.prepared[-1] == partly.folder
    assert after[0].outcome["result"] == other.outcome["result"]
    assert [e["J"] for e in after[0].log] == [e["J"] for e in other.log]
    assert after[0].outcome["held_out"] == other.outcome["held_out"]
    # Both processes say what they ran with, and the time of the first one is not known any more.
    assert len(after[0].commits) == 2 and len(other.commits) == 1
    assert after[0].outcome["cpu_seconds"] is None and other.outcome["cpu_seconds"] > 0


def test_a_run_that_was_stopped_before_its_first_round_is_not_started_twice(toy, phase):
    toy.evaluate = told([], then=Killed())
    with pytest.raises(Killed):
        trials.run(phase, job())
    toy.evaluate = scattered
    trials.run(phase, job())
    trial, = trials.collect(phase)
    assert trial.outcome and len(trial.log) == 3


def test_two_processes_never_work_on_the_same_run(toy, phase):
    toy.make(job(), CALM, finished=False)
    folder = trials.started(phase)[job()]
    with open(folder / "lock", "w") as other:
        trials.fcntl.flock(other, trials.fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="another process"):
            trials.run(phase, job())
    toy.evaluate = told(CALM, then=Killed())
    with pytest.raises(Killed):  # it got to work now
        trials.run(phase, job())


def test_one_run_that_crashes_does_not_keep_the_others_from_running(toy, phase, started, monkeypatch):
    prepare = trials.prepare

    def broken(phase, a_job, folder):
        if a_job == job("push off", seed=0):
            raise ArithmeticError
        return prepare(phase, a_job, folder)
    monkeypatch.setattr(trials, "prepare", broken)
    toy.rule = dataclasses.replace(RULE, simulation_budget=budget(1))
    assert grid(phase) == [job("push off", seed=0)]
    assert len(started) == 6 and sum(t.outcome is not None for t in trials.collect(phase)) == 5


def test_a_run_with_other_settings_is_neither_continued_nor_taken_for_this_one(toy, phase, started):
    toy.make(job(), [row([100, 100, 90], [0, 3, -3])])
    changed = phase._replace(files=phase.files._replace(config={**phase.files.config, "rho_max": 3.0}))
    with pytest.raises(ValueError, match="rho_max"):
        grid(changed)
    assert started == []  # this is found out before anything is trained
    # What another task is given makes no difference here.
    other = {**phase.files.config, "reference_return": {**phase.files.config["reference_return"], "push_t": 1.0}}
    toy.evaluate = scattered
    assert grid(phase._replace(files=phase.files._replace(config=other))) == []


def test_nothing_is_trained_if_one_of_the_tasks_has_no_reference_return(toy, phase, started):
    returns = {**phase.files.config["reference_return"], "walker": {1: None}}
    phase = phase._replace(files=phase.files._replace(config={**phase.files.config, "reference_return": returns}))
    with pytest.raises(ValueError, match="walker, rung 1"):
        grid(phase, task=None)
    assert started == []


def test_the_script_writes_its_report_from_what_there_is(toy, phase, monkeypatch, tmp_path):
    toy.make(job("push on"), [row([100, 100, 90], [0, 3, -3])] * 2)
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(trials, "REPO", tmp_path)
    monkeypatch.setattr(trials, "read", lambda path: phase)
    monkeypatch.setattr("sys.argv", ["phase_4.py", "--config", "configs/phase_4.yaml", "--no-train"])
    phase_4 = script("phase_4")
    trials.main(phase_4.__file__, phase_4.__doc__, phase_4.report)
    assert "Runs finished: 1 of 12" in (tmp_path / "reports" / "phase_4.md").read_text()


# How far the favorite moved


def entries(*rows, delta=1.0):
    """(favorite, installed, places, spreads) per round, as they stand in a log."""
    return [{"favorite": f, "installed": new, "J": [100.0, 101.0], "z": [[x, x] for x in places], "spread": spreads}
            for f, new, places, spreads in rows]


def test_the_favorite_is_followed_from_round_to_round_and_from_where_it_became_the_favorite():
    log = entries((0, None, [0, 5], [0, 0]), (0, None, [0.5, 5], [0, 0]), (0, 1, [1.5, 6], [0, 0]),
                  (1, None, [9, 4], [0, 0]), (1, None, [9, 5], [0, 0]))
    found = trials.moves(log, delta=0.5)
    assert [m.label for m in found] == [0, 0, 0, 1, 1]
    assert found[0].moved is None and found[0].since is None  # nobody knows where it was before the first round
    assert [m.moved for m in found[1:]] == pytest.approx([1, 2, 4, 2])
    assert [m.since for m in found[1:]] == pytest.approx([1, 3, 4, 2])  # label 1 was at 6 when it took over
    assert [m.J for m in found] == [100, 100, 100, 101, 101]


def test_a_favorite_without_a_behavior_has_not_moved_by_any_known_distance():
    inf = NO_BEHAVIOR
    log = entries((0, None, [0, 5], [inf, 0]), (0, None, [3, 5], [0, 0]), (0, None, [0, 5], [inf, 0]),
                  (0, None, [4, 5], [0, 0]), (0, None, [5, 5], [0, 0]))
    found = trials.moves(log, delta=1.0)
    assert [m.moved for m in found] == [None, None, None, None, pytest.approx(1)]
    assert [m.since for m in found] == [None, None, None, pytest.approx(1), pytest.approx(2)]


def test_rounds_at_the_start_can_be_left_out_and_still_say_where_the_favorite_came_from(toy, phase):
    toy.make(job(), DRAGGED)
    trial, = trials.collect(phase)
    whole, late, last = (trials.drag(trial, skip) for skip in (0, 2, 3))
    assert (whole.left, whole.rounds, whole.below) == (1, 3, 2)
    assert (late.left, late.rounds, late.below) == (1, 2, 2) and late.largest == pytest.approx(2)
    assert (last.left, last.rounds) == (0, 1)


# The reports


def test_the_report_of_phase_3_has_every_label(toy, phase):
    phase.config.update(arms={"labels": OFF}, tasks={"point_mass": None, "walker": [1]})
    toy.make(job("labels"), [row([100, 99, 101], [0, 3, -3]), row([100, 99.5, 101], [0, 0.2, 0.1], [0.1, 0.2, 0.3])])
    toy.make(job("labels", task="walker", rung=1), [row([100, 99, 80], [0, 3, 6])])
    text = the_report("phase_3", phase)
    assert "Runs finished: 2 of 4" in text and "Never started: 2" in text
    assert "1 held a single behavior" in text and "1 held more than one" in text
    assert cells_of(text, "0", "0") == [["0", "0", "100.0", "A", "0.10", "0.00", "yes"],
                                        ["0", "0", "100.0", "A", "0.10", "0.00", "yes"]]
    assert cells_of(text, "0", "1") == [["0", "1", "99.5", "A", "0.20", "0.20", "yes"],
                                        ["0", "1", "99.0", "B", "0.10", "3.00", "yes"]]
    assert cells_of(text, "0", "2")[1] == ["0", "2", "80.0", "C", "0.10", "6.00", "no"]  # it earns too little
    held, = cells_of(text, "point_mass", "0")
    assert held[2] == "1" and held[-1] == "3 1"  # they were apart once
    assert cells_of(text, "walker, rung 1", "0")[0][2] == "2"


def test_a_label_without_a_behavior_is_said_to_have_none(toy, phase):
    phase.config.update(arms={"labels": OFF}, tasks={"point_mass": None})
    toy.make(job("labels"), [row([100, 99, math.nan], [0, 0, 0], [0.1, NO_BEHAVIOR, 0.7])])
    text = the_report("phase_3", phase)
    assert cells_of(text, "0", "1") == [["0", "1", "99.0", "none", "-", "-", "no"]]
    assert cells_of(text, "0", "2") == [["0", "2", "not a number", "mixed", "0.70", "0.00", "no"]]
    assert "inf" not in text.lower().replace("information", "")


def test_a_run_without_any_label_that_counts_is_not_called_alike(toy, phase):
    phase.config.update(arms={"labels": OFF}, tasks={"point_mass": None})
    toy.make(job("labels"), [row([100, 99, 99], [0, 0, 0], NO_BEHAVIOR)])
    text = the_report("phase_3", phase)
    assert "0 held a single behavior" in text and "1 held none" in text
    toy.make(job("labels", seed=1), [row([100, 99, 99], [0, 0, 0])])
    assert "1 held a single behavior" in the_report("phase_3", phase)


CALM = [row([100, 100, 100], [0, 3, -3])] * 4
DRAGGED = [row([100, 100, 100], [0, 3, -3]), row([100, 100, 100], [0.2, 3, -3]), row([97, 100, 99], [2.2, 4, -3])]
DRAGGED = DRAGGED + [row([97, 97, 97], [2.3, 4, -3])]


def test_a_dragged_favorite_cannot_be_overlooked(toy, phase):
    phase.config.update(arms={"push on": ON, "push off": OFF}, tasks={"point_mass": None})
    toy.make(job("push on"), DRAGGED)
    toy.make(job("push off"), [row([100, 100, 100], [0, 0.1, 0.1])] * 4)
    text = the_report("phase_4", phase)
    # Before the numbers that the phase is named after.
    assert text.index("## Is the favorite dragged along?") < text.index("## Behaviors held")
    loudly = ("**The favorite left its place more often with the push than without it: in 1 of 3 rounds against 0 of "
              "3.**")
    summary, = (line for line in text.splitlines() if line.startswith("**What came out.**"))
    assert loudly in summary and text.count(loudly) == 2 and "do not have the same code" not in text
    on, off = cells_of(text, "point_mass", "0", "on"), cells_of(text, "point_mass", "0", "off")
    assert on == [["point_mass", "0", "on", "1 of 3", "**2.00**", "**2.20**", "2 of 4", "97.0"]]
    assert off == [["point_mass", "0", "off", "0 of 3", "0.00", "0.00", "0 of 4", "100.0"]]
    third, = cells_of(text, "2")
    assert third == ["2", "2", "1", "2.00", third[4], "**2.00**", "0.00", "97.0, replaced", "100.0"]


def test_a_favorite_that_moves_as_much_without_the_push_is_not_called_dragged(toy, phase):
    phase.config.update(arms={"push on": ON, "push off": OFF}, tasks={"point_mass": None})
    for arm in ("push on", "push off"):
        toy.make(job(arm), DRAGGED)
    text = the_report("phase_4", phase)
    assert "left its place no more often with the push than without it: in 1 of 3 rounds against 1 of 3." in text
    assert "In 0 of 1 pairs of runs the labels held more behaviors" in text


def test_a_run_that_is_not_finished_is_shown_and_not_counted(toy, phase):
    phase.config.update(arms={"push on": ON, "push off": OFF}, tasks={"point_mass": None})
    toy.make(job("push on"), CALM)
    toy.make(job("push off"), DRAGGED[:3], finished=False)
    text = the_report("phase_4", phase)
    assert "Runs finished: 1 of 4" in text and "point_mass, seed 0, push off (rounds so far: 3)" in text
    assert "No pair of runs has finished yet" in text
    assert cells_of(text, "point_mass", "0", "off")[0][2] == "off"
    last, = cells_of(text, "3")
    assert last[2] == last[4] == last[6] == last[8] == "-"  # the other arm has not come so far


def test_a_report_can_be_written_before_there_is_anything_to_report(toy, phase):
    phase.config.update(arms={"push on": ON, "push off": OFF})
    toy.make(job("push on"), [], finished=False)  # killed in its first round
    for name in PHASES:
        text = the_report(name, phase)
        assert f"Runs finished: 0 of {len(trials.jobs(phase.config))}" in text and "rounds so far: 0" in text


def test_the_report_of_phase_5_tells_the_story_of_every_round(toy, phase):
    phase.config.update(arms={"the method": {"push": True, "judge": True}}, tasks={"point_mass": None})
    # Label 1 is ahead by return, then the judge prefers the rival at 4, and then nobody else is left.
    toy.make(job("the method"), [
        row([100, 103, 90], [0, -3, 4]), row([90, 103, 103], [0, -3, 4]), row([90, 90, 103], [0, -3, 4])], y_stop=0.3)
    text = the_report("phase_5", phase)
    first, second, third = (cells_of(text, str(i))[0] for i in range(3))
    assert first[1:3] == ["0", "label 1, by return"] and second[1:3] == ["1", "label 2, by the judge (4 of 4)"]
    assert third[1:3] == ["2", "-"]
    assert [first[6], second[6]] == ["1 (1 in all)", "5 (6 in all)"]
    trial, = trials.collect(phase)
    assert third[3:5] == [f"{trial.log[2]['c']:.2f}", f"{trial.log[2]['rho']:.2f}"]
    assert [r[5] for r in (first, second, third)] == ["4.00", "7.00", "7.00"]
    assert first[7] == "no verdict yet" and third[7] == f"{trial.log[2]['accuracy']:.2f} of 1"
    end, = cells_of(text, "point_mass", "0")
    assert end[2:6] == ["yes", "1.00", "1", "yes"]
    assert "the simulation budget is spent" in end
    assert "The wanted behavior was the favorite at the end in 1 of 1" in text


def test_a_run_in_which_nothing_tied_says_that_the_judge_had_nothing_to_compare(toy, phase):
    phase.config.update(arms={"the method": {"push": True, "judge": True}}, tasks={"point_mass": None})
    toy.make(job("the method"), [row([100, 90, 80], [-3, 3, 4])] * 3)
    text = the_report("phase_5", phase)
    assert "In 1 of 1 no label ever tied with the favorite, so the judge had nothing to compare" in text
    end, = cells_of(text, "point_mass", "0")
    assert end[2] == "**no**" and end[4] == "never"
    assert "no acceptable behavior found" in " ".join(end)
    assert all(cells_of(text, str(i))[0][7] == "no verdict yet" for i in range(3))


def test_a_final_policy_below_the_band_is_reported_as_a_failure(toy, phase):
    phase.config.update(arms={"the method": {"push": True, "judge": True}}, tasks={"point_mass": None})
    inner = [row([100, 90, 80], [4, 3, -4])] * 2
    toy.make(job("the method"), inner)
    path = trials.started(phase)[job("the method")] / "outcome.json"
    outcome = json.loads(path.read_text())
    outcome["result"].update(slipped=True, J=91.0)
    path.write_text(json.dumps(outcome))
    text = the_report("phase_5", phase)
    assert "**no**, the band starts at 98.0 | 91.0" in text and "inside the band in 0 of 1" in text


def test_every_report_has_the_table_that_all_phases_share_with_the_plain_learner_beside(toy, phase):
    phase.config.update(arms={"labels": OFF}, tasks={"point_mass": None})
    toy.make(job("labels"), [row([80, 70, 70], [0, 0, 0]), row([100, 99, 99], [0, 0, 0])])
    plain, curve = phase.runs.parent / "phase_1" / "a", [{"steps": 10, "seconds": 5.0, "return": 110.0}]
    plain.mkdir(parents=True)
    (plain / "result.json").write_text(json.dumps({
        "job": job("fpopp")._asdict(), "curve": curve, "steps_per_iteration": 5, "gpu_memory_mib": 100,
        "cpu_seconds": 3.0, "held_out": 109.0}))
    text = the_report("phase_3", phase)
    assert "| Quantity | plain FPO++ | labels |" in text
    assert "| Final return | 110.0 (1 seed) | 100.0 (1 seed) |" in text
    assert "| Distance from the best | 0.0 (1 seed) | 10.0 (1 seed) |" in text
    trial, = trials.collect(phase)
    assert f"| Simulator steps to convergence | 10 (1 seed) | {trial.log[1]['steps']:,} (1 seed) |" in text


def test_a_report_says_which_code_its_runs_come_from(toy, phase):
    toy.make(job("push on"), CALM)
    toy.make(job("push off"), CALM)
    path = trials.started(phase)[job("push off")] / "run.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "git_commit": "0123456789", "git_dirty": False}))
    path = trials.started(phase)[job("push on")] / "run.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "git_commit": "abcdefabcdef", "git_dirty": True}))
    text = the_report("phase_4", phase)
    assert "0123456 (1 run)" in text and "abcdefa with changes that were not committed (1 run)" in text
    assert "In 1 of 1 pairs the two runs do not have the same code and settings" in text
