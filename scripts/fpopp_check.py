"""Trains our FPO++ on the ten tasks of FPO's Table 1 and averages the result.

Finished runs are skipped, so an interrupted check continues where it stopped.
"""

import argparse
import json
import pickle
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

from tb_fpo.runlog import REPO, start_run

PUBLISHED = 759.3  # FPO, arXiv:2507.21053, Table 1


def run_one(config, task, seed):
    import jax

    from tb_fpo import envs, fpopp
    from tb_fpo.benchmark import GpuMemory, convergence_index

    learner = {**config["learner"], **config["overrides"].get(task, {})}
    run_dir = start_run("fpopp_check", {"task": task, "impl": config["impl"], "learner": learner}, seed)
    cpu = time.process_time()
    with GpuMemory() as memory:
        result = fpopp.train(envs.load(task, config["impl"]), fpopp.config_from_dict(learner), seed,
                             progress=lambda point: print(task, seed, point, flush=True))
    hit = result.curve[convergence_index([p["return"] for p in result.curve])]
    (run_dir / "params.pkl").write_bytes(pickle.dumps(jax.device_get((result.params, result.normalizer))))
    # Written last: its presence is what marks the run as finished.
    (run_dir / "result.json").write_text(json.dumps({
        "task": task, "seed": seed, "curve": result.curve, "final_return": result.curve[-1]["return"],
        "converged_steps": hit["steps"], "converged_seconds": hit["seconds"],
        "wall_seconds": result.curve[-1]["seconds"], "gpu_memory_mib": memory.peak,
        "cpu_seconds": time.process_time() - cpu}, indent=2))


def finished():
    results = [json.loads(p.read_text()) for p in (REPO / "runs" / "fpopp_check").glob("*/result.json")]
    return {(r["task"], r["seed"]): r for r in results}


def summarize(config):
    done, means = finished(), []
    for task in config["tasks"]:
        returns = [done[task, s]["final_return"] for s in config["seeds"] if (task, s) in done]
        if returns:
            means.append(statistics.mean(returns))
            spread = statistics.stdev(returns) if len(returns) > 1 else float("nan")
            print(f"{task:16s} {means[-1]:7.1f} +- {spread:5.1f}  ({len(returns)} seeds)")
    if means:
        print(f"average over {len(means)} tasks: {statistics.mean(means):.1f}   FPO published: {PUBLISHED}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.task:
        return run_one(config, args.task, args.seed)
    # Seed by seed, so a partial check already covers every task. Each run gets
    # its own process, which is what makes its peak memory its own.
    for seed in config["seeds"]:
        for task in config["tasks"]:
            if (task, seed) not in finished():
                subprocess.run([sys.executable, __file__, "--config", args.config, "--task", task,
                                "--seed", str(seed)], check=True)
    summarize(config)


if __name__ == "__main__":
    main()
