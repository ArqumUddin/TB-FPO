"""Phase 2: trains more seeds of the plain learners, measures every final policy, counts ties."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
import yaml

from tb_fpo import census, evaluation, experiment, measure, tasks
from tb_fpo.runlog import REPO, start_run


def planned(config, plan, learner=None):
    """Every run of the census, seed by seed."""
    return [job for job in experiment.jobs({**plan, "seeds": range(config["seeds"])}, learner)
            if job.seed < census.seeds(config, job.task, job.learner)]


def policies(directory):
    """The finished runs, by job."""
    return {experiment.Job(**json.loads(p.read_text())["job"]): p.parent for p in directory.glob("*/result.json")}


def is_measured(run_dir, task, whole, size):
    """Whether a policy has a result with everything in it that is measured today. `size` is that of z."""
    path = run_dir / "measure.json"
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    return measure.quantities(task, whole) <= result.keys() and len(result["z"]) == size


def measure_missing(config, plan, directory, scales, settle, whole_scales):
    """Writes measure.json next to every finished policy that has none, or one from before
    something was added to the measurement."""
    cells = {}
    for job, run_dir in sorted(policies(directory).items(), key=str):
        counts = job.seed < census.seeds(config, job.task, job.learner)
        if counts and not is_measured(run_dir, job.task, job.task in whole_scales, len(scales[job.task])):
            cells.setdefault(job[:3], []).append(run_dir)
    key = jax.random.PRNGKey(config["start_seed"])
    for (task, rung, learner), run_dirs in cells.items():
        env, cell = tasks.load(task, rung), plan["tasks"][task]
        settings, make = cell["learners"][learner], experiment.LEARNERS[learner].policy
        measured = measure.measurer(task, env, lambda env, params: make(env, settings, params),
                                    settings["episode_length"], config, scales[task],
                                    evaluation.Push(**cell["push"]) if "push" in cell else None, settle[task],
                                    whole_scales.get(task))
        for run_dir in run_dirs:
            result = measured(experiment.restore(run_dir / "params.pkl"), key)
            (run_dir / "measure.json").write_text(json.dumps(result, indent=1))
        print(task, rung, learner, len(run_dirs), "measured", flush=True)


def write_report(path, config, plan, directory):
    cells = {}
    for job, run_dir in sorted(policies(directory).items(), key=str):
        if job.seed < census.seeds(config, job.task, job.learner) and (run_dir / "measure.json").exists():
            row = {"learner": job.learner, **json.loads((run_dir / "measure.json").read_text())}
            cells.setdefault((job.task, job.rung), []).append(row)
    few = ", ".join(f"only {n} for {learner} on {task}" for task, learners in config.get("fewer_seeds", {}).items()
                    for learner, n in learners.items())
    lines = ["# Phase 2: the census of ties", "",
             f"Policies measured: {sum(map(len, cells.values()))} of {len(planned(config, plan))}. Each is scored on {config['episodes']} "
             "episodes from the same start states.", "",
             *([f"A learner has {config['seeds']} seeds on a task and rung, but {few}, to save time. A rare behavior is "
                "easier to miss with fewer.", ""] if few else []),
             "A row is one behavior. Its share is the share of a learner's seeds that ended in it. There is a tie "
             f"when two behaviors at least delta apart have mean returns within {100 * config['tolerance']:.0f}% of the "
             "best. Delta and that tolerance were fixed beforehand (docs/TASKS.md). Which foot leads was made part of a "
             "behavior after walkers that limp had been seen, so each table also says what is found without it. A policy "
             "whose episodes differ by too much among themselves has no single behavior.", ""]
    for (task, rung), rows in sorted(cells.items(), key=str):
        title = task + (f", rung {rung}" if rung else "")
        lines.append(census.report(title, rows, config["delta"][task], config["tolerance"],
                                   config["whole_episode"]["delta"].get(task),
                                   config["without_side"]["delta"].get(task)))
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--learner", help="train only this learner's runs")
    parser.add_argument("--no-train", action="store_true", help="use only the runs that have finished")
    parser.add_argument("--report", type=Path, default=REPO / "reports" / "phase_2.md")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    plan_path = args.config.parent / config["policies"]
    plan, directory = yaml.safe_load(plan_path.read_text()), REPO / "runs" / plan_path.stem
    if not args.no_train:
        # The runs of Phase 1 are the first seeds of the census.
        experiment.run_missing(str(REPO / "scripts" / "phase_1.py"), str(plan_path),
                               planned(config, plan, args.learner), directory)
    start_run(args.config.stem, config, config["start_seed"])
    scales, whole = ({k: np.array(v) for k, v in json.loads((args.config.parent / name).read_text()).items()}
                     for name in ("feature_scales.json", config["whole_episode"]["scales"]))
    drawn = yaml.safe_load((args.config.parent / "feature_scales.yaml").read_text())["tasks"]
    measure_missing(config, plan, directory, scales, {k: c.get("settle", 0) for k, c in drawn.items()},
                    {k: v for k, v in whole.items() if k in config["whole_episode"]["delta"]})
    write_report(args.report, config, plan, directory)


if __name__ == "__main__":
    main()
