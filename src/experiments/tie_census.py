"""Measures the final policies of the plain learners and counts the ties among them."""

import json

import jax
import numpy as np

from src.behavior import census, evaluation, measure
from src.experiments import configs, experiment, setup
from src.experiments.runlog import REPO, start_run
from src.experiments.tables import title
from src.method import rounds
from src.tasks import tasks


def planned(config, plan, learner=None):
    """Every run of the census, seed by seed."""
    return [job for job in experiment.jobs({**plan, "seeds": range(config["seeds"])}, learner)
            if job.seed < census.seeds(config, job.task, job.learner)]


def counted(config, directory):
    """The folders of the finished runs that the census counts, by job."""
    found = {experiment.Job(**json.loads(path.read_text())["job"]): path.parent
             for path in sorted(directory.glob("*/result.json"))}
    return {job: run_dir for job, run_dir in sorted(found.items(), key=str)
            if job.seed < census.seeds(config, job.task, job.learner)}


def is_measured(run_dir, task, whole, size):
    """Whether a policy has a result with everything in it that is measured today. `size` is that of z."""
    path = run_dir / "measure.json"
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    return measure.quantities(task, whole) <= result.keys() and len(result["z"]) == size


def measure_missing(config, plan, directory, scales, settle, whole_scales):
    """Writes measure.json next to every finished policy that has none, or one that lacks a quantity."""
    cells = {}
    for job, run_dir in counted(config, directory).items():
        if not is_measured(run_dir, job.task, job.task in whole_scales, len(scales[job.task])):
            cells.setdefault(job[:3], []).append(run_dir)
    key = jax.random.PRNGKey(config["start_seed"])
    for (task, level, learner), run_dirs in cells.items():
        env, cell = tasks.load(task, level), plan["tasks"][task]
        settings, make = cell["learners"][learner], experiment.LEARNERS[learner].policy
        measured = measure.measurer(task, env, lambda env, params: make(env, settings, params),
                                    settings["episode_length"], config, scales[task],
                                    evaluation.Push(**cell["push"]) if "push" in cell else None, settle[task],
                                    whole_scales.get(task))
        for run_dir in run_dirs:
            result = measured(rounds.load(run_dir / "params.pkl"), key)
            rounds.write(run_dir / "measure.json", json.dumps(result, indent=1).encode())
        print(task, level, learner, len(run_dirs), "measured", flush=True)


def tables(config, plan, directory, findings=""):
    """The text of the report, from the policies that are measured. `findings` is what somebody wrote by hand."""
    cells = {}
    for job, run_dir in counted(config, directory).items():
        if (run_dir / "measure.json").exists():
            row = {"learner": job.learner, **json.loads((run_dir / "measure.json").read_text())}
            cells.setdefault((job.task, job.level), []).append(row)
    few = ", ".join(f"only {n} for {learner} on {task}" for task, learners in config.get("fewer_seeds", {}).items()
                    for learner, n in learners.items())
    lines = ["# The census of ties", "", *([findings] if findings else []), "## The tables", "",
             f"Policies measured: {sum(map(len, cells.values()))} of {len(planned(config, plan))}. Each is scored on "
             f"{config['episodes']} episodes from the same start states.", "",
             *([f"A learner has {config['seeds']} seeds on a task and level, but {few}, to save time. A rare behavior "
                "is easier to miss with fewer.", ""] if few else []),
             "A row is one behavior. Its share is the share of a learner's seeds that ended in it. There is a tie when "
             f"two behaviors at least delta apart have mean returns within {100 * config['tolerance']:.0f}% of the "
             "best. Delta and that tolerance were fixed beforehand (docs/TASKS.md). Which foot leads was made part of "
             "a behavior after walkers that limp had been seen, so each table also says what is found without it. A "
             "policy whose episodes differ by too much among themselves has no single behavior.", ""]
    for (task, level), rows in sorted(cells.items(), key=str):
        lines.append(census.report(title(task, level), rows, config["delta"][task], config["tolerance"],
                                   config["whole_episode"]["delta"].get(task),
                                   config["without_side"]["delta"].get(task)))
    return "\n".join(lines)


def train_missing(config_path, learner=None):
    """Trains the seeds that the census needs and nobody has trained yet."""
    config = configs.read(config_path)
    plan_path = config_path.parent / config["policies"]
    experiment.run_missing(plan_path, planned(config, configs.read(plan_path), learner), REPO / "runs" / plan_path.stem)


def report(config_path, findings=""):
    """Measures the finished policies that are not measured yet, and returns the text of the report."""
    config, folder = configs.read(config_path), config_path.parent
    plan_path = folder / config["policies"]
    plan, directory = configs.read(plan_path), REPO / "runs" / plan_path.stem
    start_run(config_path.stem, config, config["start_seed"])
    scales, settle = setup.scales(folder)
    whole = json.loads((folder / config["whole_episode"]["scales"]).read_text())
    measure_missing(config, plan, directory, scales, settle,
                    {k: np.array(v) for k, v in whole.items() if k in config["whole_episode"]["delta"]})
    return tables(config, plan, directory, findings)
