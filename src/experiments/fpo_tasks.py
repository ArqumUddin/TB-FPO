"""Trains one learner on the ten tasks of FPO's Table 1 and averages the result.

Finished runs are skipped, so an interrupted check continues where it stopped.
"""

import json
import statistics
import subprocess
import sys
import time

import jax

from src.experiments import configs
from src.experiments.benchmark import GpuMemory, convergence_index
from src.experiments.runlog import MAIN, REPO, start_run
from src.learners import fpopp
from src.method import rounds
from src.tasks import envs

PUBLISHED = 759.3  # FPO, arXiv:2507.21053, Table 1


def run_one(config_path, task, seed):
    config = configs.read(config_path)
    learner = {**config["learner"], **config["overrides"].get(task, {})}
    run_dir = start_run(config_path.stem, {"task": task, "impl": config["impl"], "learner": learner}, seed)
    cpu = time.process_time()
    with GpuMemory() as memory:
        result = fpopp.train(envs.load(task, config["impl"]), fpopp.config_from_dict(learner), seed,
                             progress=lambda point: print(task, seed, point, flush=True))
    hit = result.curve[convergence_index([p["return"] for p in result.curve])]
    rounds.save(run_dir / "params.pkl", jax.device_get((result.params, result.normalizer)))
    # Written last: its presence is what marks the run as finished.
    (run_dir / "result.json").write_text(json.dumps({
        "task": task, "seed": seed, "curve": result.curve, "final_return": result.curve[-1]["return"],
        "converged_steps": hit["steps"], "converged_seconds": hit["seconds"],
        "wall_seconds": result.curve[-1]["seconds"], "gpu_memory_mib": memory.peak,
        "cpu_seconds": time.process_time() - cpu}, indent=2))


def finished(name):
    results = [json.loads(p.read_text()) for p in (REPO / "runs" / name).glob("*/result.json")]
    return {(r["task"], r["seed"]): r for r in results}


def summarize(config, done):
    means = []
    for task in config["tasks"]:
        returns = [done[task, s]["final_return"] for s in config["seeds"] if (task, s) in done]
        if returns:
            means.append(statistics.mean(returns))
            spread = statistics.stdev(returns) if len(returns) > 1 else float("nan")
            print(f"{task:16s} {means[-1]:7.1f} +- {spread:5.1f}  ({len(returns)} seeds)")
    if means:
        print(f"average over {len(means)} tasks: {statistics.mean(means):.1f}   FPO published: {PUBLISHED}")


def run_missing(config_path):
    """Every run gets its own process, which is what makes its peak memory its own."""
    config, done = configs.read(config_path), finished(config_path.stem)
    # Seed by seed, so a partial check already covers every task.
    for seed in config["seeds"]:
        for task in config["tasks"]:
            if (task, seed) not in done:
                subprocess.run([sys.executable, str(MAIN), "check-learner", "--config", str(config_path), "--task",
                                task, "--seed", str(seed)], check=True)
                done = finished(config_path.stem)
    summarize(config, done)
