"""Runs a grid of tasks, rungs, learners and seeds, and summarizes it.

Every run gets its own process, so its peak memory is its own, and a grid that was
interrupted continues with the runs that are missing.
"""

import json
import math
import statistics
import subprocess
import sys
import time
import typing

import jax

from src.behavior import evaluation
from src.experiments.benchmark import GpuMemory, convergence_index
from src.experiments.runlog import MAIN, REPO, start_run
from src.learners import fpopp, ppo
from src.method import rounds
from src.tasks import tasks


class Job(typing.NamedTuple):
    task: str
    rung: int | None
    learner: str
    seed: int


class Learner(typing.NamedTuple):
    train: typing.Callable  # (env, settings, seed, progress, eval_env) -> curve, params
    policy: typing.Callable  # (env, settings, params) -> act(obs, key)
    steps_per_iteration: typing.Callable  # settings -> simulator steps


def _train_fpopp(env, settings, seed, progress, eval_env=None):
    result = fpopp.train(env, fpopp.config_from_dict(settings), seed, progress, eval_env)
    return result.curve, (result.params, result.normalizer)


LEARNERS = {
    "ppo": Learner(ppo.train, ppo.policy,
                   lambda s: s["batch_size"] * s["num_minibatches"] * s["unroll_length"]),
    "fpopp": Learner(_train_fpopp,
                     lambda env, s, params: fpopp.policy(*params, fpopp.config_from_dict(s), env),
                     lambda s: fpopp.config_from_dict(s).steps_per_iteration),
}


def jobs(config, learner=None):
    if learner not in (None, *LEARNERS):
        raise ValueError(f"unknown learner {learner}")
    # Seed by seed, so that a partial grid already covers every cell.
    return [Job(task, rung, name, seed) for seed in config["seeds"]
            for task, cell in config["tasks"].items()
            for rung in cell.get("rungs", [None]) for name in cell["learners"] if learner in (None, name)]


def title(task, rung):
    return task + (f", rung {rung}" if rung else "")


def disturbed(env, act_on, cell, test, length, seed):
    """The return on held-out starts, and for the robots under a push and on another floor.

    `act_on(env)` is the policy in an environment, `cell` the task in learners.yaml, and `test` its `evaluation`.
    """
    variants = {"held_out": (env, None)}
    if cell.get("push"):
        variants["push"] = (env, evaluation.Push(**cell["push"]))
        variants["friction"] = (evaluation.with_friction(env, test["friction"]), None)
    # The same start states for every variant and learner, and none from training.
    key, found = jax.random.PRNGKey(1_000_000 + seed), {}
    for variant, (changed, push) in variants.items():
        act = act_on(changed)
        score = jax.jit(lambda k: evaluation.returns(changed, act, k, test["num_envs"], length, push))
        found[variant] = float(score(key).mean())
    return found


def run(name, config, job):
    """Trains one policy, scores it, and writes both next to its config."""
    cell, learner = config["tasks"][job.task], LEARNERS[job.learner]
    settings, test = cell["learners"][job.learner], config["evaluation"]
    run_dir = start_run(name, {"job": job._asdict(), "settings": settings, "push": cell.get("push"),
                               "vary_command": cell.get("vary_command", False),
                               "evaluation": test}, job.seed)
    env, cpu = tasks.load(job.task, job.rung), time.process_time()
    training = tasks.load(job.task, job.rung, vary_command=True) if cell.get("vary_command") else env
    with GpuMemory() as memory:
        curve, params = learner.train(training, settings, job.seed, lambda p: print(*job, p, flush=True), eval_env=env)
    result = {"job": job._asdict(), "curve": curve, "gpu_memory_mib": memory.peak,
              "cpu_seconds": time.process_time() - cpu,
              "steps_per_iteration": learner.steps_per_iteration(settings)}
    rounds.save(run_dir / "params.pkl", jax.device_get(params))
    result.update(disturbed(env, lambda env: learner.policy(env, settings, params), cell, test,
                            settings["episode_length"], job.seed))
    # Written last: its presence is what marks the run as finished.
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))


def finished(directory):
    results = (json.loads(p.read_text()) for p in directory.glob("*/result.json"))
    return {Job(**r["job"]): r for r in results}


def run_missing(config_path, wanted, directory):
    done = finished(directory)
    for job in wanted:
        if job not in done:
            subprocess.run([sys.executable, str(MAIN), "train", "--config", str(config_path), "--job",
                            json.dumps(job)], check=True)
            done = finished(directory)  # somebody else may be at work in there too


def _spread(values):
    if any(v is None for v in values):
        return None
    if not all(map(math.isfinite, values)):  # physics that broke. statistics.stdev raises on it
        return float("nan"), float("nan")
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else float("nan")


def summarize(results):
    """Mean and standard deviation over seeds of every benchmark quantity, per cell."""
    cells, best = {}, {}
    for job, r in results.items():
        final = r["curve"][-1]["return"]
        hit = r["curve"][convergence_index([p["return"] for p in r["curve"]])]
        cells.setdefault(job[:3], []).append({
            "final_return": final, "convergence_seconds": hit["seconds"], "convergence_steps": hit["steps"],
            "convergence_iterations": hit["steps"] / r["steps_per_iteration"],
            "held_out": r["held_out"], "push": r.get("push"), "friction": r.get("friction"),
            "gpu_memory_mib": r["gpu_memory_mib"], "gpu_hours": r["curve"][-1]["seconds"] / 3600,
            "cpu_seconds": r["cpu_seconds"]})
        if math.isfinite(final):  # or every learner's distance would not be a number either
            best[job[:2]] = max(final, best.get(job[:2], float("-inf")))
    rows = {}
    for cell, runs in cells.items():
        for r in runs:
            r["distance_from_best"] = best.get(cell[:2], float("nan")) - r["final_return"]
        rows[cell] = {"seeds": len(runs), **{k: _spread([r[k] for r in runs]) for k in runs[0]}}
    return rows


_LINES = [("final_return", "Final return", ",.1f"), ("convergence_seconds", "Time to convergence (s)", ",.0f"),
          ("convergence_iterations", "Iterations to convergence", ",.0f"),
          ("convergence_steps", "Simulator steps to convergence", ",.0f"),
          ("held_out", "Return on held-out starts", ",.1f"), ("push", "Return under a push", ",.1f"),
          ("friction", "Return under changed friction", ",.1f"),
          ("distance_from_best", "Distance from the best", ",.1f"),
          ("gpu_memory_mib", "Peak GPU memory (MiB)", ",.0f"), ("gpu_hours", "GPU-hours per run", ".3f"),
          ("cpu_seconds", "CPU time per run (s)", ",.0f")]


def _show(value, seeds, form):
    if value is None:
        return "not measured"
    mean, deviation = value
    if math.isnan(mean):
        return "not a number in at least one run"
    return f"{mean:{form}} (1 seed)" if seeds == 1 else f"{mean:{form}} ± {deviation:{form}}"


def benchmark_tables(rows):
    """Section 4's table for every task and rung, one column per learner."""
    cells = {}
    for (task, rung, learner), row in rows.items():
        cells.setdefault((task, rung), {})[learner] = row
    text = []
    for (task, rung), learners in cells.items():
        text += [f"### {title(task, rung)}", "",
                 "| Quantity | " + " | ".join(learners) + " |", "|---" * (len(learners) + 1) + "|",
                 "| Seeds | " + " | ".join(str(r["seeds"]) for r in learners.values()) + " |"]
        text += [f"| {label} | " + " | ".join(_show(r[k], r["seeds"], form) for r in learners.values()) + " |"
                 for k, label, form in _LINES]
        text.append("")
    return "\n".join(text)


def learner_check(root, names):
    """FPO++ against plain FPO on FPO's ten tasks, with the same steps and with more."""
    def load(name):
        scores = {}
        for p in sorted((root / name).glob("*/result.json")):
            r = json.loads(p.read_text())
            scores.setdefault(r["task"], []).append(r["final_return"])
        return scores

    def show(values):
        return _show(_spread(values), len(values), ".0f")

    fpo, equal, longer = (load(names[k]) for k in ("fpo", "equal", "longer"))
    lines = ["| Task | FPO | FPO++, same steps | FPO++, three times the steps |", "|---|---|---|---|"]
    lines += [f"| {t} | {show(fpo[t])} | {show(equal[t])} | {show(longer[t]) if t in longer else 'not needed'} |"
              for t in sorted(equal)]
    averages = [statistics.mean(statistics.mean(s[t]) for t in equal) for s in (fpo, equal, {**equal, **longer})]
    lines.append("| **Average** | " + " | ".join(f"{a:.0f}" for a in averages) + " |")
    return "\n".join([*lines, "", f"FPO's published average is {names['published']} (arXiv:2507.21053, Table 1). The "
                      "FPO column is our own run of it with the same trainer."])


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
        benchmark_tables(summarize({j: results[j] for j in planned if j in results}))])
