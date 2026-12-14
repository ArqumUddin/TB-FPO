"""Checks our learner on the ten tasks of FPO's Table 1."""

import json
import statistics
import subprocess
import sys
import time

import jax

from src.experiments import configs
from src.experiments.benchmark import GpuMemory, convergence_index
from src.experiments.runlog import MAIN, REPO, start_run
from src.experiments.tables import show_spread, table
from src.learners import fpopp
from src.method import rounds
from src.tasks import envs

PUBLISHED = 759.3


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
    (run_dir / "result.json").write_text(json.dumps({
        "task": task, "seed": seed, "curve": result.curve, "final_return": result.curve[-1]["return"],
        "converged_steps": hit["steps"], "converged_seconds": hit["seconds"],
        "wall_seconds": result.curve[-1]["seconds"], "gpu_memory_mib": memory.peak,
        "cpu_seconds": time.process_time() - cpu}, indent=2))


def results(folder):
    """The result of every finished run."""
    return [json.loads(path.read_text()) for path in sorted(folder.glob("*/result.json"))]


def finished(folder):
    """The final returns by task and seed."""
    return {(r["task"], r["seed"]): r["final_return"] for r in results(folder)}


def run_missing(config_path):
    """Trains what is missing, each run in its own process, and prints the averages."""
    config, folder = configs.read(config_path), REPO / "runs" / config_path.stem
    for seed in config["seeds"]:
        for task in config["tasks"]:
            if (task, seed) not in finished(folder):
                subprocess.run([sys.executable, str(MAIN), "check-learner", "--config", str(config_path), "--task",
                                task, "--seed", str(seed)], check=True)
    done, averages = finished(folder), []
    for task in config["tasks"]:
        returns = [done[task, seed] for seed in config["seeds"]]
        averages.append(statistics.mean(returns))
        print(f"{task:16s} {show_spread(returns, '.1f')}")
    print(f"average over {len(averages)} tasks with {len(config['seeds'])} seeds: {statistics.mean(averages):.1f}   "
          f"FPO published: {PUBLISHED}")


def learner_check(runs, names):
    """FPO++ against plain FPO, with the same steps and with more, as a table."""
    def returns(name):
        found = {}
        for r in results(runs / name):
            found.setdefault(r["task"], []).append(r["final_return"])
        return found

    fpo, equal, longer = (returns(names[name]) for name in ("fpo", "equal", "longer"))
    if not equal or equal.keys() - fpo.keys():
        return f"The runs of {names['fpo']} and {names['equal']} are not here, so there is nothing to compare."
    rows = [[task, show_spread(fpo[task], ".0f"), show_spread(equal[task], ".0f"),
             show_spread(longer[task], ".0f") if task in longer else "not needed"] for task in sorted(equal)]
    averages = [statistics.mean(statistics.mean(found[task]) for task in equal)
                for found in (fpo, equal, {**equal, **longer})]
    rows.append(["**Average**", *(f"{average:.0f}" for average in averages)])
    return "\n".join([*table(["Task", "FPO", "FPO++, same steps", "FPO++, three times the steps"], rows),
                      f"FPO's published average is {names['published']} (arXiv:2507.21053, Table 1). The FPO column is "
                      "our own run of it with the same trainer."])
