"""The runs of a study: which ones there are, one of them from start to end, and what the reports share."""

import collections
import dataclasses
import fcntl
import json
import math
import signal
import subprocess
import sys
import time
import types
import typing
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from src.behavior import census
from src.experiments import configs, experiment, setup, tables
from src.experiments.benchmark import GpuMemory, benchmark_tables
from src.experiments.runlog import MAIN, REPO, start_run
from src.learners import fpopp
from src.method import judge, rounds, schedule
from src.tasks import tasks
from src.vlm import in_runs


class Study(typing.NamedTuple):
    """A config with arms, rounds.yaml as it changes it, the folder that its runs are in, and the config's path."""
    name: str
    config: dict
    files: setup.Files
    runs: Path
    path: Path | None = None


KEYS = {"rounds", "changes", "arms", "seeds", "tasks", "groups", "task_by_task", "choice", "checks", "judges", "beside"}


def _lay_over(files, changes, whose):
    """The files with some `changes` laid over rounds.yaml."""
    rule = changes.get("rule", {})
    unknown = [*(changes.keys() - files.config.keys()), *(rule.keys() - files.config["rule"].keys())]
    if unknown:
        raise ValueError(f"{whose} changes {', '.join(unknown)}, which rounds.yaml does not have")
    return files._replace(config={**files.config, **changes, "rule": {**files.config["rule"], **rule}})


def read(path, runs=REPO / "runs"):
    """Reads the config of a study and lays its `changes` over rounds.yaml."""
    config = configs.read(path)
    if unknown := config.keys() - KEYS:
        raise ValueError(f"{path} has {', '.join(sorted(unknown))}, which nothing reads")
    files = _lay_over(setup.read(path.parent / config["rounds"]), config.get("changes", {}), path)
    study = Study(path.stem, config, files, Path(runs) / path.stem, path)
    in_runs.check(study)
    for name, arm in config.get("arms", {}).items():
        wrong = arm.keys() - {"push", "judge", "changes"}
        wrong |= {"push"} & arm.get("changes", {}).get("rule", {}).keys()
        if wrong:
            raise ValueError(f"{path}: the arm {name} cannot have {', '.join(wrong)} where it stands")
        files_of(study, name)
    for name, group in config.get("groups", {}).items():
        if unknown := [arm for arm in group["arms"] if arm not in config["arms"]]:
            raise ValueError(f"{path}: the group {name} has {', '.join(unknown)}, which is none of the arms")
    return study


def flat(config):
    """rounds.yaml with the numbers of its rule beside all others."""
    return {name: value for name, value in {**config, **config["rule"]}.items() if name != "rule"}


def files_of(study, name):
    """The study's files as one of its arms changes them."""
    arm = study.config["arms"][name]
    files = _lay_over(study.files, arm.get("changes", {}), f"the arm {name}")
    return _lay_over(files, {"rule": {"push": arm["push"]}}, name)


def _grids(config):
    """The groups of a study by name. A config without any is one group, with the same seeds for every task."""
    if "groups" in config:
        return config["groups"]
    return {None: {"arms": config["arms"], "tasks": {
        name: {"seeds": config["seeds"], "levels": levels or [None]} for name, levels in config["tasks"].items()}}}


def jobs(config, task=None, group=None):
    """Every run of a study, with the arm's name in the place of the learner's."""
    grids = _grids(config)
    if group not in (None, *grids):
        raise ValueError(f"unknown group {group}")
    chosen = [grids[group]] if group else list(grids.values())
    if task is not None and not any(task in grid["tasks"] for grid in chosen):
        raise ValueError(f"unknown task {task}")
    found = []
    for grid in chosen:
        mine = [experiment.Job(name, level, arm, seed) for name, cell in grid["tasks"].items() if task in (None, name)
                for seed in (range(cell["seeds"]) if isinstance(cell["seeds"], int) else cell["seeds"])
                for level in cell.get("levels", [None]) for arm in grid["arms"]]
        found += mine if config.get("task_by_task") else sorted(mine, key=lambda job: job.seed)
    return list(dict.fromkeys(found))


def run_name(job):
    return f"{tables.title(job.task, job.level)}, seed {job.seed}, {job.learner}"


class NoJudge(judge.Judge):
    """Nobody to ask. There is never a verdict or a grade, so return alone chooses the favorite."""

    def compare(self, first, second):
        raise judge.Unreadable

    def grade(self, clip):
        raise judge.Unreadable


def prepare(study, job, folder):
    """What setup.prepare gives, as the job's arm has it."""
    arm, files, judged = study.config["arms"][job.learner], files_of(study, job.learner), {}
    if not arm["judge"]:
        wanted = {**files.config["utility"], job.task: []}
        files, judged = files._replace(config={**files.config, "utility": wanted}), {"judge": NoJudge()}
    elif in_runs.named(arm):
        judged = in_runs.made(study, job, folder, files.config["rule"]["tries"])
    run = setup.prepare(files, job.task, job.level, job.seed, folder, **judged)
    if not arm["judge"]:
        run.clip = lambda state, k, measured: judge.Clip(math.nan)
    elif in_runs.named(arm):
        in_runs.announce(run, run_name(job))
    return run


def described(study, job):
    """All that decides how a run goes, for its config.yaml."""
    files, arm = files_of(study, job.learner), study.config["arms"][job.learner]
    config, cell = files.config, files.plan["tasks"][job.task]
    try:
        numbers = dataclasses.asdict(setup.settings(files, job.task, job.level))
        liked = setup.preference(config, job.task) if arm["judge"] else None
    except ValueError as error:
        raise ValueError(f"{tables.title(job.task, job.level)} cannot be run: {error}") from error
    about = {"job": job._asdict(), "arm": arm, "settings": numbers,
             "learner": setup.learner(files, job.task), "push": cell.get("push"),
             "vary_command": cell.get("vary_command", False), "label_dim": config["label_dim"],
             "window": config["window"], "inform_critic": config["inform_critic"][job.task],
             "scales": files.scales[job.task].tolist(), "settle": files.settle[job.task],
             "evaluation": files.plan["evaluation"]}
    if numbers := setup.substitute(files, job.task, job.level):
        about["generator"] = numbers
    if arm["judge"]:
        judged = in_runs.described(study, job) if in_runs.named(arm) else {"p": config["p"]}
        about.update(judged, utility=liked, wanted=config["wanted"][job.task], measurement={
            name: files.census[name] for name in ("start_seed", "episodes", "friction", "payload", "reached", "stride",
                                                  "recovery")})
    return about


def started(study):
    """The folder of every run that was ever started, by job."""
    return {experiment.Job(**yaml.safe_load(path.read_text())["job"]): path.parent
            for path in study.runs.glob("*/config.yaml")}


def check_same(folder, about):
    """Raises if a folder holds a run with other settings than the ones it would be given today. A setting that the
    run does not name came later, and it ran as its default."""
    opened = lambda x: {**x, **x["settings"], "settings": None}
    old, new = (opened(yaml.safe_load(text)) for text in ((folder / "config.yaml").read_text(), yaml.safe_dump(about)))
    later = {field.name: field.default for field in dataclasses.fields(rounds.Settings)
             if field.default is not dataclasses.MISSING}
    changed = sorted(name for name in old.keys() | new.keys() if old.get(name, later.get(name)) != new.get(name))
    if changed:
        raise ValueError(f"{folder} holds this run with another {', '.join(changed)}. Move it away to run it again.")


def disturbed(study, job, act_on):
    """As experiment.run has it for the plain learners, so that their numbers can stand beside these."""
    cell = study.files.plan["tasks"][job.task]
    return {"push": None, "friction": None, **experiment.disturbed(
        tasks.load(job.task, job.level), act_on, cell, study.files.plan["evaluation"],
        cell["learners"]["fpopp"]["episode_length"], job.seed)}


def run(study, job):
    """Trains one job from where it stands and scores its final policy. Its outcome.json marks a finished run."""
    about, folder = described(study, job), started(study).get(job)
    continued = folder is not None
    if continued:
        check_same(folder, about)
    else:
        folder = start_run(study.runs.name, about, job.seed, study.runs.parent)
    with open(folder / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process is at work in {folder}") from None
        if continued:
            start_run("continued", about, job.seed, folder)
        _train(study, job, folder, continued)


def _train(study, job, folder, continued):
    began, cpu = time.perf_counter(), time.process_time()
    with GpuMemory() as memory:
        trained = prepare(study, job, folder)
        before = trained.standing.round
        while trained.end() is None:
            entry = trained.round()
            print(f"{run_name(job)}: round {entry['round']}, return {entry['J'][chosen(entry)]:.4g}, "
                  f"behaviors held {entry['behaviors']}, {entry['seconds']:.0f} s", flush=True)
        result = trained.run()
    elapsed = time.perf_counter() - began
    outcome = {"result": result, "gpu_memory_mib": memory.peak,
               "cpu_seconds": None if continued else time.process_time() - cpu,
               "other_seconds": elapsed - sum(e["seconds"] for e in read_log(folder)[before:])}
    policy = rounds.load(folder / "policy.pkl")
    known = jax.tree.map(jnp.asarray, (policy["params"], policy["normalizer"]))
    act_on = lambda env: fpopp.policy(*known, trained.trainer.config, env, label=policy["label"])
    last = trained.clip(types.SimpleNamespace(**policy), policy["label"], None)
    outcome.update(disturbed(study, job, act_on), utility=last.utility, measured=last.measured)
    rounds.write(folder / "outcome.json", json.dumps(outcome, indent=1).encode())


def run_missing(config_path, study, task=None, group=None):
    """Runs what is not finished, each in its own process. Returns the jobs that did not get to their end."""
    waiting, folders = [], started(study)
    for job in jobs(study.config, task, group):
        about, folder = described(study, job), folders.get(job)
        if folder:
            check_same(folder, about)
        if not (folder and (folder / "outcome.json").exists()):
            waiting.append(job)
    failed = []
    for job in waiting:
        command = [sys.executable, str(MAIN), "run", "--config", str(config_path), "--job", json.dumps(job)]
        code = subprocess.run(command).returncode
        if -code in (signal.SIGINT, signal.SIGTERM):
            raise SystemExit(f"stopped in the middle of {run_name(job)}. It goes on from there next time")
        failed += [job] if code else []
    return failed


class Trial(typing.NamedTuple):
    """A run that was started: its settings, a log entry per round, its outcome if finished, a commit per process."""
    job: experiment.Job
    folder: Path
    settings: dict
    log: list
    outcome: dict | None
    commits: list


def read_log(folder):
    """An entry for every round that was written to its end."""
    path = folder / "rounds.jsonl"
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    return [json.loads(line) for line in lines if line.endswith("\n")]


def _commit(path):
    record = json.loads(path.read_text())
    return record["git_commit"][:7] + (" with changes that were not committed" if record["git_dirty"] else "")


def _json(path, missing):
    return json.loads(path.read_text()) if path.exists() else missing


def collect(study):
    """All planned runs that were started, task by task and level by level."""
    planned, folders = jobs(study.config), started(study)
    cells = list(dict.fromkeys(job[:2] for job in planned))
    return [Trial(job, folders[job], _json(folders[job] / "settings.json", {}), read_log(folders[job]),
                  _json(folders[job] / "outcome.json", None),
                  [_commit(path) for path in (folders[job] / "run.json",
                                              *sorted(folders[job].glob("continued/*/run.json")))])
            for job in sorted(planned, key=lambda job: cells.index(job[:2])) if job in folders]


def chosen(entry):
    """The favorite that a round leaves behind."""
    return entry["favorite"] if entry["installed"] is None else entry["installed"]


class Drag(typing.NamedTuple):
    """Rounds in which the favorite of one run left its place, of so many for which that is known."""
    left: int
    rounds: int


def drag(trial, skip=0):
    """How often the favorite ended a round at least delta from where it was measured one round before."""
    def place(entry, k):
        return np.array(entry["z"][k]) if entry and np.isfinite(entry["spread"][k]) else None
    log, moved = trial.log, []
    for before, entry in list(zip([None, *log], log))[skip:]:
        was, now = (place(e, entry["favorite"]) for e in (before, entry))
        if was is not None and now is not None:
            moved.append(float(census.distance(now, was)) / trial.settings["delta"])
    return Drag(sum(x >= 1 for x in moved), len(moved))


def allowance(entry, s):
    """e = beta (K_alive - 1), or beta with the crowd averaged, the most that a challenger may pay for its place.
    Without the push, what it would have been."""
    K, crowd = int(sum(entry["alive"])) if "alive" in entry else s["K"], s.get("crowd", "sum")
    beta = entry.get("beta") or schedule.weight(entry["x"], s["epsilon"], s["e_max"], K, crowd)
    return beta * schedule.reach(K, crowd)


def given_up(log, s):
    """What the challengers gave up while exploring, as a share of the allowance. Median over all rounds."""
    shares = [(e["J_ref"] - J) / allowance(e, s) for e in log if "landed" in e and "x" in e
              for k, J in enumerate(e["landed"]["J"]) if k != e["favorite"]]
    return tables.typical([x for x in shares if math.isfinite(x)]).middle


STOPS = {"confident": "confident in a favorite with good grades", "budget": "the judge's budget is spent",
         "simulation budget": "the simulation budget is spent", "judged": "the judge has chosen among all labels"}


def progress(study, found):
    """How many of the planned runs there are, and which code they come from."""
    planned, done = jobs(study.config), [t for t in found if t.outcome]
    running = [f"{run_name(t.job)} (rounds so far: {len(t.log)})" for t in found if not t.outcome]
    lines = [f"Runs finished: {len(done)} of {len(planned)}."]
    lines += [f"Not finished: {'; '.join(running)}."] if running else []
    lines += [f"Never started: {len(planned) - len(found)}."] if len(planned) > len(found) else []
    commits = collections.Counter(commit for t in found for commit in dict.fromkeys(t.commits))
    code = ", ".join(f"{commit} ({n} run{'s' if n > 1 else ''})" for commit, n in commits.items())
    lines += [f"Code: {code}."] if found else []
    return " ".join(lines)


def curve(trial):
    """The return of a finished run over steps and seconds: the favorite's after every round, then the final policy's."""
    seconds, result = np.cumsum([e["seconds"] for e in trial.log]).tolist(), trial.outcome["result"]
    found = [{"steps": e["steps"], "seconds": s, "return": e["J"][chosen(e)]} for e, s in zip(trial.log, seconds)]
    return found + [{"steps": result["steps"], "seconds": sum(e["seconds"] for e in trial.log)
                     + trial.outcome["other_seconds"], "return": result["J"]}]


def benchmark(study, found):
    """The table that every study reports (Section 4 of the instructions), with the plain learner beside."""
    cells = list(dict.fromkeys(job[:2] for job in jobs(study.config)))
    plain = experiment.finished(study.runs.parent / Path(study.files.config["policies"]).stem)
    results = {job._replace(learner="plain FPO++"): r for job, r in plain.items()
               if job.learner == "fpopp" and job[:2] in cells}
    for t in found:
        if t.outcome:
            learner = fpopp.config_from_dict(setup.learner(files_of(study, t.job.learner), t.job.task))
            results[t.job] = {**t.outcome, "curve": curve(t), "steps_per_iteration": learner.steps_per_iteration}
    if not any(t.outcome for t in found):
        return ["No run has finished yet.", ""]
    results = dict(sorted(results.items(), key=lambda item: cells.index(item[0][:2])))
    return ["Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per "
            "round, so convergence is seen a round late at most. Steps and time include all measurements. A run that "
            "was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest "
            "final return in this table.", "", benchmark_tables(results)]
