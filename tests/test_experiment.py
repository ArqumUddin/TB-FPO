"""A grid of runs: what is left to do, and how its results are summarized."""

import importlib.util
import json

import jax
import numpy as np
import pytest

from tb_fpo import evaluation, experiment, tasks
from tb_fpo.runlog import REPO
from tb_fpo.scenes import PointMass

CONFIG = {
    "seeds": [0, 1],
    "evaluation": {"num_envs": 8, "friction": 0.5},
    "tasks": {
        "walker": {"rungs": [1, 2], "push": {"dof": 1, "speed": -1.0, "every": 200}, "learners": {
            "ppo": {"num_timesteps": 1}, "fpopp": {"num_timesteps": 2}}},
        "push_t": {"learners": {"ppo": {"num_timesteps": 3}}},
    },
}

PPO = dict(num_timesteps=2_000, num_evals=2, num_envs=16, batch_size=16, num_minibatches=2, unroll_length=5,
           num_updates_per_batch=1, episode_length=20, num_eval_envs=4, normalize_observations=True,
           policy_hidden=[8], value_hidden=[8])
FPOPP = dict(flow=dict(hidden=[8], activation="elu", output_scale=0.25, flow_steps=4), critic_hidden=[8],
             limits=dict(clip=0.05, loss=20.0, log_ratio=10.0), num_pairs=2, learning_rate=1e-3,
             max_grad_norm=1.0, discount=0.9, gae_lambda=0.95, reward_scaling=1.0, value_coef=0.5,
             num_envs=16, unroll_length=5, batch_size=16, num_minibatches=2, num_updates=1,
             num_timesteps=2_000, num_evals=2, num_eval_envs=4, episode_length=20)
SMALL = {"ppo": PPO, "fpopp": FPOPP}


def test_every_cell_is_visited_once_per_seed_and_all_cells_before_the_next_seed():
    jobs = experiment.jobs(CONFIG)
    assert len(jobs) == len(set(jobs)) == 2 * (2 * 2 + 1)
    assert [j.seed for j in jobs] == [0] * 5 + [1] * 5
    assert experiment.Job("push_t", None, "ppo", 0) in jobs


def result(job, final, **more):
    curve = [{"steps": 0, "seconds": 5.0, "return": 0.0}, {"steps": 100, "seconds": 20.0, "return": final * 0.99},
             {"steps": 200, "seconds": 30.0, "return": final}]
    return {"job": job._asdict(), "curve": curve, "steps_per_iteration": 50, "gpu_memory_mib": 1000,
            "cpu_seconds": 40.0, "held_out": final - 1, **more}


def test_only_runs_that_finished_count(tmp_path):
    job = experiment.Job("push_t", None, "ppo", 0)
    (tmp_path / "a").mkdir()
    assert experiment.finished(tmp_path) == {}
    (tmp_path / "a" / "result.json").write_text(json.dumps(result(job, 10.0)))
    assert list(experiment.finished(tmp_path)) == [job]


def test_summary_of_a_cell():
    jobs = [experiment.Job("walker", 1, learner, seed) for learner in ("ppo", "fpopp") for seed in (0, 1)]
    finals = [100.0, 80.0, 70.0, 60.0]
    rows = experiment.summarize({j: result(j, f, push=f / 2) for j, f in zip(jobs, finals)})
    ppo = rows["walker", 1, "ppo"]
    assert ppo["seeds"] == 2
    assert ppo["final_return"] == pytest.approx((90.0, np.std([100, 80], ddof=1)))
    # Within 2% of the final value from the second evaluation on.
    assert ppo["convergence_steps"][0] == 100 and ppo["convergence_seconds"][0] == 20
    assert ppo["convergence_iterations"][0] == 2
    # The best is shared by both learners.
    assert rows["walker", 1, "fpopp"]["distance_from_best"][0] == pytest.approx(100 - 65)
    assert ppo["push"][0] == 45 and ppo["friction"] is None


def test_a_run_whose_return_is_not_a_number_is_shown_and_spoils_no_other_learner():
    jobs = [experiment.Job("walker", 1, learner, seed) for learner in ("ppo", "fpopp") for seed in (0, 1)]
    rows = experiment.summarize({j: result(j, f) for j, f in zip(jobs, [float("nan"), 80.0, 70.0, 60.0])})
    assert rows["walker", 1, "fpopp"]["distance_from_best"][0] == pytest.approx(80 - 65)
    text = experiment.benchmark_tables(rows)
    assert "| Final return | not a number in at least one run | 65.0 ± 7.1 |" in text


def test_a_saved_policy_acts_exactly_as_it_did_after_training(tmp_path):
    env = tasks.load("point_mass")
    for learner, settings in SMALL.items():
        curve, params = experiment.LEARNERS[learner].train(env, settings, 0, lambda point: None)
        experiment.save(tmp_path / learner, params)
        scores = [evaluation.returns(env, experiment.LEARNERS[learner].policy(env, settings, p),
                                     jax.random.PRNGKey(1), 4, 20)
                  for p in (params, experiment.restore(tmp_path / learner))]
        np.testing.assert_allclose(scores[0], scores[1], rtol=1e-4)
        assert len(curve) >= 2


def test_the_report_shows_every_cell_and_marks_what_was_not_measured():
    jobs = [experiment.Job("walker", 1, "ppo", 0), experiment.Job("walker", 1, "ppo", 1),
            experiment.Job("push_t", None, "fpopp", 0)]
    results = {j: result(j, f) for j, f in zip(jobs, (100.0, 80.0, 50.0))}
    text = experiment.benchmark_tables(experiment.summarize(results))
    assert "### walker, rung 1" in text and "### push_t" in text
    assert "| Final return | 90.0 ± 14.1 |" in text
    assert "| Return under a push | not measured |" in text
    # One seed has no spread, and the table must not suggest otherwise.
    assert "| Final return | 50.0 (1 seed) |" in text


def test_the_grid_can_be_limited_to_one_learner():
    assert {j.learner for j in experiment.jobs(CONFIG, learner="ppo")} == {"ppo"}
    assert len(experiment.jobs(CONFIG, learner="ppo")) == 6
    with pytest.raises(ValueError, match="learner"):
        experiment.jobs(CONFIG, learner="pppo")


class Paying(PointMass):
    """The point mass, but every step earns the same fixed amount."""

    def __init__(self, amount):
        super().__init__("jax")
        self._amount = amount

    def step(self, state, action):
        return super().step(state, action).replace(reward=jax.numpy.asarray(self._amount, float))


@pytest.mark.parametrize("learner", ["ppo", "fpopp"])
def test_the_curve_is_scored_on_the_evaluation_task_and_not_the_training_task(learner):
    curve, _ = experiment.LEARNERS[learner].train(Paying(1.0), SMALL[learner], 0, lambda point: None, eval_env=Paying(3.0))
    assert [p["return"] for p in curve] == pytest.approx([60.0] * len(curve))  # 20 steps


def test_what_was_written_by_hand_is_still_there_after_the_tables_are_made_again(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("phase_1", REPO / "scripts/phase_1.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script.experiment, "learner_check", lambda *args: "")
    results = {job: result(job, 10.0) for job in experiment.jobs(CONFIG)}
    config = {**CONFIG, "learner_check": {}}
    script.write_report(tmp_path / "phase_1.md", config, results)
    assert "Found by hand." not in (tmp_path / "phase_1.md").read_text()
    (tmp_path / "phase_1_findings.md").write_text("Found by hand.\n")
    script.write_report(tmp_path / "phase_1.md", config, results)
    assert "Found by hand." in (tmp_path / "phase_1.md").read_text()
