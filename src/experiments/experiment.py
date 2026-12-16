"""Trains the plain learners on a grid of tasks, levels and seeds, and reports on them."""

import json
import subprocess
import sys
import time
import typing

import jax

from src.behavior import evaluation, measure
from src.experiments import configs, setup
from src.experiments.benchmark import GpuMemory, benchmark_tables
from src.experiments.fpo_tasks import learner_check
from src.experiments.runlog import MAIN, REPO, start_run
from src.learners import fpopp, ppo, trpo
from src.method import rounds
from src.tasks import tasks


class Job(typing.NamedTuple):
    task: str
    level: int | None
    learner: str
    seed: int


class Learner(typing.NamedTuple):
    """`train` gives the curve and the parameters, `policy` an act(obs, key), `steps_per_iteration` simulator steps."""
    train: typing.Callable
    policy: typing.Callable
    steps_per_iteration: typing.Callable


def _train_fpopp(env, settings, seed, progress, eval_env=None, keep=None):
    result = fpopp.train(env, fpopp.config_from_dict(settings), seed, progress, eval_env, keep)
    return result.curve, (result.params, result.normalizer)


LEARNERS = {
    "ppo": Learner(ppo.train, ppo.policy,
                   lambda s: s["batch_size"] * s["num_minibatches"] * s["unroll_length"]),
    "fpopp": Learner(_train_fpopp,
                     lambda env, s, params: fpopp.policy(*params, fpopp.config_from_dict(s), env),
                     lambda s: fpopp.config_from_dict(s).steps_per_iteration),
    "trpo": Learner(trpo.train, trpo.policy, lambda s: trpo.config_from_dict(s).steps_per_iteration),
}
LEARNERS["fpo"] = LEARNERS["fpopp"]


def jobs(config, learner=None):
    if learner not in (None, *LEARNERS):
        raise ValueError(f"unknown learner {learner}")
    return [Job(task, level, name, seed) for seed in config["seeds"]
            for task, cell in config["tasks"].items()
            for level in cell.get("levels", [None]) for name in cell["learners"] if learner in (None, name)]


def disturbed(env, act_on, cell, test, length, seed):
    """The return on held-out starts, and for the robots under a push and on another floor."""
    variants = {"held_out": (env, None)}
    if cell.get("push"):
        variants["push"] = (env, evaluation.Push(**cell["push"]))
        variants["friction"] = (evaluation.with_friction(env, test["friction"]), None)
    key, found = jax.random.PRNGKey(1_000_000 + seed), {}
    for variant, (changed, push) in variants.items():
        act = act_on(changed)
        score = jax.jit(lambda k: evaluation.returns(changed, act, k, test["num_envs"], length, push))
        found[variant] = float(score(key).mean())
    return found


def snapshots(job, cell, settings, census, env, kept):
    """The policy at every point of the curve, from the parameters `kept` with each point. Its return, behavior and
    spread are measured as the census config `census` measures a final policy for measure.json."""
    folder = REPO / "configs"
    census, (scales, settle) = configs.read(folder / census), setup.scales(folder)
    make = LEARNERS[job.learner].policy
    measured = measure.measurer(job.task, env, lambda env, params: make(env, settings, params),
                                settings["episode_length"], census, scales[job.task],
                                evaluation.Push(**cell["push"]) if "push" in cell else None, settle[job.task])
    key = jax.random.PRNGKey(census["start_seed"])
    return [{"steps": point["steps"], "seconds": point["seconds"],
             **{k: v for k, v in measured(params, key, ()).items() if k in ("return", "z", "spread")}}
            for point, params in kept]


def run(name, config, job):
    """Trains one policy, scores it, and writes both next to its config. If the evaluation names a census config as
    `snapshots`, the policy at every point of the curve is measured too, after training."""
    cell, learner = config["tasks"][job.task], LEARNERS[job.learner]
    settings, test = cell["learners"][job.learner], config["evaluation"]
    run_dir = start_run(name, {"job": job._asdict(), "settings": settings, "push": cell.get("push"),
                               "vary_command": cell.get("vary_command", False),
                               "evaluation": test}, job.seed)
    env, cpu = tasks.load(job.task, job.level), time.process_time()
    training = tasks.load(job.task, job.level, vary_command=True) if cell.get("vary_command") else env
    kept = []
    keep = (lambda point, params: kept.append((point, params))) if test.get("snapshots") else None
    with GpuMemory() as memory:
        curve, params = learner.train(training, settings, job.seed, lambda p: print(*job, p, flush=True), eval_env=env,
                                      keep=keep)
    result = {"job": job._asdict(), "curve": curve, "gpu_memory_mib": memory.peak,
              "cpu_seconds": time.process_time() - cpu,
              "steps_per_iteration": learner.steps_per_iteration(settings)}
    rounds.save(run_dir / "params.pkl", jax.device_get(params))
    result.update(disturbed(env, lambda env: learner.policy(env, settings, params), cell, test,
                            settings["episode_length"], job.seed))
    if keep:
        result["snapshots"] = snapshots(job, cell, settings, test["snapshots"], env, kept)
    rounds.write(run_dir / "result.json", json.dumps(result, indent=2).encode())


def finished(directory):
    results = (json.loads(p.read_text()) for p in directory.glob("*/result.json"))
    return {Job(**r["job"]): r for r in results}


def run_missing(config_path, wanted, directory):
    done = finished(directory)
    for job in wanted:
        if job not in done:
            subprocess.run([sys.executable, str(MAIN), "train", "--config", str(config_path), "--job",
                            json.dumps(job)], check=True)
            done = finished(directory)


def report(config, results, findings=""):
    """The text of the report on the plain learners. `findings` is what somebody wrote by hand."""
    planned = jobs(config)
    missing = [j for j in planned if j not in results]
    return "\n".join([
        "# The plain learners", "",
        f"Runs finished: {len(planned) - len(missing)} of {len(planned)}. "
        "Values are mean ± standard deviation over seeds.", "",
        "Convergence is the first evaluation from which return stays within 2% of its final value. "
        "Times include compiling. The best known return of a task is the highest final return of any "
        "run in this report. Held-out starts are drawn from a separate random stream. The push is a "
        "sudden change of body speed that repeats through the episode, and the changed friction is "
        f"{config['evaluation']['friction']} times the normal one.", "",
        *([findings] if findings else []),
        "## Is our FPO++ sound?", "",
        "FPO's ten Playground tasks, zero-sampled, mean ± standard deviation over seeds. With FPO's own number "
        "of simulator steps FPO++ falls short on six of them, so those six were trained again with three times "
        "as many and nothing else changed.", "",
        learner_check(REPO / "runs", config["learner_check"]), "", "## Benchmark", "",
        benchmark_tables({j: results[j] for j in planned if j in results})])
