"""The runs of Phases 3 to 6: which ones there are, one of them from start to end, and what their reports share.

An arm is one way to run the method: with the push or without it, with a judge or without one, and with
`changes` of its own laid over rounds.yaml, like those of a phase. rounds.py does the training and writes down
every round. All that a report says about a run is worked out from that.
"""

import argparse
import collections
import dataclasses
import fcntl
import json
import math
import os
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

from tb_fpo import census, evaluation, experiment, fpopp, judge, rounds, tasks
from tb_fpo.benchmark import GpuMemory
from tb_fpo.runlog import REPO, start_run


class Phase(typing.NamedTuple):
    name: str
    config: dict
    files: rounds.Files  # rounds.yaml as this phase changes it, and everything it builds on
    runs: Path  # every run has its own folder in here


def _lay_over(files, changes, whose):
    """The files with some `changes` laid over rounds.yaml."""
    rule = changes.get("rule", {})
    # A misspelled name would otherwise change nothing, and nobody would notice.
    unknown = [*(changes.keys() - files.config.keys()), *(rule.keys() - files.config["rule"].keys())]
    if unknown:
        raise ValueError(f"{whose} changes {', '.join(unknown)}, which rounds.yaml does not have")
    return files._replace(config={**files.config, **changes, "rule": {**files.config["rule"], **rule}})


def read(path, runs=REPO / "runs"):
    """Reads the config of a phase and lays its `changes` over rounds.yaml."""
    config = yaml.safe_load(path.read_text())
    files = _lay_over(rounds.read(path.parent / config["rounds"]), config.get("changes", {}), path)
    phase = Phase(path.stem, config, files, Path(runs) / path.stem)
    for name, arm in config.get("arms", {}).items():
        wrong = arm.keys() - {"push", "judge", "changes"}
        # Said in two places, one of the two would win without a word.
        wrong |= {"push"} & arm.get("changes", {}).get("rule", {}).keys()
        if wrong:
            raise ValueError(f"{path}: the arm {name} cannot have {', '.join(wrong)} where it stands")
        files_of(phase, name)
    for name, group in config.get("groups", {}).items():
        if unknown := [arm for arm in group["arms"] if arm not in config["arms"]]:
            raise ValueError(f"{path}: the group {name} has {', '.join(unknown)}, which is none of the arms")
    return phase


def files_of(phase, name):
    """The phase's files as one of its arms changes them."""
    arm = phase.config["arms"][name]
    files = _lay_over(phase.files, arm.get("changes", {}), f"the arm {name}")
    return _lay_over(files, {"rule": {"push": arm["push"]}}, name)


def _of_group(group, task):
    cells = {name: cell for name, cell in group["tasks"].items() if task in (None, name)}
    seeds = lambda cell: range(cell["seeds"]) if isinstance(cell["seeds"], int) else cell["seeds"]  # so many, or these
    found = [job for name, cell in cells.items() for job in experiment.jobs({"seeds": seeds(cell), "tasks": {
        name: {"rungs": cell.get("rungs", [None]), "learners": group["arms"]}}})]
    return sorted(found, key=lambda job: job.seed)  # a part of a group then covers every cell already


def jobs(config, task=None, group=None):
    """Every run of a phase, with the arm's name in the place of the learner's.

    A phase with `groups` has a grid for each. A run that stands in several of them is the same run.
    """
    groups = config.get("groups", {})
    if group not in (None, *groups):
        raise ValueError(f"unknown group {group}")
    chosen = [groups[group]] if group else list(groups.values()) or [config]
    if task is not None and not any(task in grid["tasks"] for grid in chosen):
        raise ValueError(f"unknown task {task}")
    if groups:
        return list(dict.fromkeys(job for grid in chosen for job in _of_group(grid, task)))
    grid = {name: {"rungs": rungs or [None], "learners": config["arms"]} for name, rungs in config["tasks"].items()
            if task in (None, name)}
    found = experiment.jobs({"seeds": config["seeds"], "tasks": grid})
    if config.get("task_by_task"):
        found.sort(key=lambda job: list(grid).index(job.task))
    return found


def title(job, seed=True):
    return job.task + (f", rung {job.rung}" if job.rung else "") + (f", seed {job.seed}" if seed else "")


# What an arm can take out of the method


class NoJudge(judge.Judge):
    """Nobody to ask. There is never a verdict or a grade, so return alone chooses the favorite."""

    def compare(self, first, second):  # and nothing is counted as a call either
        raise judge.Unreadable

    def grade(self, clip):
        raise judge.Unreadable


def prepare(phase, job, folder):
    """What rounds.prepare gives, as the job's arm has it."""
    arm, files, judged = phase.config["arms"][job.learner], files_of(phase, job.learner), {}
    if not arm["judge"]:
        # A task for which nobody has said yet what the judge wants to see is refused. Here nobody is asked.
        wanted = {**files.config["utility"], job.task: []}
        files, judged = files._replace(config={**files.config, "utility": wanted}), {"judge": NoJudge()}
    run = rounds.prepare(files, job.task, job.rung, job.seed, folder, **judged)
    if not arm["judge"]:
        run.clip = lambda state, k, measured: judge.Clip(math.nan)  # measuring the hidden qualities takes time
    return run


# One run


def described(phase, job):
    """All that decides how a run goes, for its config.yaml. What belongs to other tasks is left out, as a
    change to it changes nothing here."""
    files, arm = files_of(phase, job.learner), phase.config["arms"][job.learner]
    config, cell = files.config, files.plan["tasks"][job.task]
    try:
        numbers = dataclasses.asdict(rounds.settings(files, job.task, job.rung))
        liked = rounds.preference(config, job.task) if arm["judge"] else None
    except ValueError as error:
        raise ValueError(f"{title(job, seed=False)} cannot be run: {error}") from error
    about = {"job": job._asdict(), "arm": arm, "settings": numbers,
             "learner": rounds.learner(files, job.task), "push": cell.get("push"),
             "vary_command": cell.get("vary_command", False), "label_dim": config["label_dim"],
             "window": config["window"], "inform_critic": config["inform_critic"][job.task],
             "scales": files.scales[job.task].tolist(), "settle": files.settle[job.task],
             "evaluation": files.plan["evaluation"]}
    if numbers := rounds.substitute(files, job.task, job.rung):
        about["generator"] = numbers
    if arm["judge"]:
        # How the hidden qualities are measured decides what the simulated judge says.
        about.update(p=config["p"], utility=liked, wanted=config["wanted"][job.task], measurement={
            name: files.census[name] for name in ("start_seed", "episodes", "friction", "payload", "reached", "stride",
                                                  "recovery")})
    return about


def started(phase):
    """The folder of every run that was ever started, by job."""
    return {experiment.Job(**yaml.safe_load(path.read_text())["job"]): path.parent
            for path in phase.runs.glob("*/config.yaml")}


def check_same(folder, about):
    """Raises if a folder holds a run with other settings than the ones it would be given today."""
    flat = lambda x: {**x, **x["settings"], "settings": None}
    old, new = (flat(yaml.safe_load(text)) for text in ((folder / "config.yaml").read_text(), yaml.safe_dump(about)))
    changed = sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))
    if changed:
        raise ValueError(f"{folder} holds this run with another {', '.join(changed)}. Move it away to run it again.")


def disturbed(phase, job, act_on):
    """The return on held-out starts, and for the robots under a push and on another floor.

    The same start states, push and floor as experiment.run has, so that Phase 1's numbers can stand beside these.
    """
    cell, test = phase.files.plan["tasks"][job.task], phase.files.plan["evaluation"]
    env, length = tasks.load(job.task, job.rung), cell["learners"]["fpopp"]["episode_length"]
    variants = {"held_out": (env, None)}
    if cell.get("push"):
        variants["push"] = (env, evaluation.Push(**cell["push"]))
        variants["friction"] = (evaluation.with_friction(env, test["friction"]), None)
    key, found = jax.random.PRNGKey(1_000_000 + job.seed), {"push": None, "friction": None}
    for name, (changed, push) in variants.items():
        score = jax.jit(lambda key: evaluation.returns(changed, act_on(changed), key, test["num_envs"], length, push))
        found[name] = float(score(key).mean())
    return found


def run(phase, job):
    """Trains one job from where it stands, scores its final policy, and writes outcome.json. That file marks
    a finished run."""
    about, folder = described(phase, job), started(phase).get(job)
    continued = folder is not None
    if continued:
        check_same(folder, about)
    else:
        folder = start_run(phase.runs.name, about, job.seed, phase.runs.parent)
    with open(folder / "lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # The two would overwrite each other's checkpoints. The lock ends with its process, however that ends.
            raise SystemExit(f"another process is at work in {folder}") from None
        if continued:
            # This process may run another version of the code than the first one did.
            start_run("continued", about, job.seed, folder)
        _train(phase, job, folder, continued)


def _train(phase, job, folder, continued):
    began, cpu = time.perf_counter(), time.process_time()
    with GpuMemory() as memory:
        trained = prepare(phase, job, folder)
        before = trained.standing.round
        while trained.end() is None:
            entry = trained.round()
            print(f"{title(job)}, {job.learner}: round {entry['round']}, return {entry['J'][chosen(entry)]:.4g}, "
                  f"behaviors held {entry['behaviors']}, {entry['seconds']:.0f} s", flush=True)
        result = trained.run()  # what comes after the last round
    elapsed = time.perf_counter() - began
    outcome = {"result": result, "gpu_memory_mib": memory.peak,
               # That of the process before this one is lost.
               "cpu_seconds": None if continued else time.process_time() - cpu,
               # The log has the time of every round. The closing stage and the last measurement are not in it.
               "other_seconds": elapsed - sum(e["seconds"] for e in _log(folder)[before:])}
    policy = rounds.load(folder / "policy.pkl")
    # It was saved as plain numpy, which compiled code cannot index.
    known = jax.tree.map(jnp.asarray, (policy["params"], policy["normalizer"]))
    act_on = lambda env: fpopp.policy(*known, trained.trainer.config, env, label=policy["label"])
    # Of the final policy. The log has it only for the rounds, before the closing stage.
    last = trained.clip(types.SimpleNamespace(**policy), policy["label"], None)
    # All that the census measures of a plain learner too, so that the two can stand side by side.
    outcome.update(disturbed(phase, job, act_on), utility=last.utility, measured=last.measured)
    part = folder / "outcome.part"
    part.write_text(json.dumps(outcome, indent=1))
    os.replace(part, folder / "outcome.json")


def run_missing(script, config_path, phase, task=None, group=None):
    """Runs what is not finished, each in a process of its own so that its peak memory is its own.
    Returns the jobs that did not get to their end."""
    waiting, folders = [], started(phase)
    for job in jobs(phase.config, task, group):
        # For all of them before the first one is trained. What is wrong should not turn up hours later.
        about, folder = described(phase, job), folders.get(job)
        if folder:
            check_same(folder, about)
        if not (folder and (folder / "outcome.json").exists()):
            waiting.append(job)
    failed = []
    for job in waiting:
        command = [sys.executable, script, "--config", str(config_path), "--job", json.dumps(job)]
        code = subprocess.run(command).returncode
        if -code in (signal.SIGINT, signal.SIGTERM):
            raise SystemExit(f"stopped in the middle of {title(job)}, {job.learner}. It goes on from there next time")
        # A crash in one run says nothing about the others, and a night is long.
        failed += [job] if code else []
    return failed


# What the runs have left


class Trial(typing.NamedTuple):
    job: experiment.Job
    folder: Path
    settings: dict  # of rounds.Settings, as the run itself wrote them down. Empty if it did not get that far.
    # Without `push`, which the arm says: what is left is the same for the two runs that Phase 4 compares
    log: list  # one entry per round that is over
    outcome: dict | None  # None while the run is not finished
    commits: list  # one per process that worked on it


def _log(folder):
    path = folder / "rounds.jsonl"
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    return [json.loads(line) for line in lines if line.endswith("\n")]  # the last one may still be being written


def _commit(path):
    record = json.loads(path.read_text())
    return record["git_commit"][:7] + (" with changes that were not committed" if record["git_dirty"] else "")


def _json(path, missing):
    return json.loads(path.read_text()) if path.exists() else missing


def collect(phase):
    """All planned runs that were started, task by task and rung by rung."""
    planned, folders = jobs(phase.config), started(phase)
    cells = list(dict.fromkeys(job[:2] for job in planned))
    folders = {job: folders.get(job) for job in sorted(planned, key=lambda job: cells.index(job[:2]))}

    def numbers(folder):
        return {name: value for name, value in _json(folder / "settings.json", {}).items() if name != "push"}
    return [Trial(job, folder, numbers(folder), _log(folder), _json(folder / "outcome.json", None),
                  [_commit(path) for path in (folder / "run.json", *sorted(folder.glob("continued/*/run.json")))])
            for job, folder in folders.items() if folder]


def chosen(entry):
    """The favorite that a round leaves behind."""
    return entry["favorite"] if entry["installed"] is None else entry["installed"]


class Move(typing.NamedTuple):
    """Where the favorite of one round ended. Distances are in units of delta, and None if either end is not known."""
    label: int
    moved: float | None  # from where it was measured one round before
    since: float | None  # from where it was when it became the favorite, or was first seen as one
    J: float


def moves(log, delta):
    """How far the favorite moved in every round, before that round replaced it or not."""
    def place(entry, k):
        # A label without a behavior has a z of zeros, which is no place.
        return np.array(entry["z"][k]) if entry and np.isfinite(entry["spread"][k]) else None

    def gap(a, b):
        return None if a is None or b is None else float(census.distance(a, b)) / delta
    found, home = [], None
    for before, entry in zip([None, *log], log):
        k = entry["favorite"]
        was, now = place(before, k), place(entry, k)
        if before is None or before["installed"] is not None:
            home = was
        found.append(Move(k, gap(now, was), gap(now, home), entry["J"][k]))
        home = now if home is None else home
    return found


class Drag(typing.NamedTuple):
    """What became of the favorites of one run."""
    left: int  # rounds in which one left its place
    rounds: int  # rounds for which that is known
    largest: float | None
    farthest: float | None
    below: int


def drag(trial, skip=0):
    """`skip` rounds at the start are not counted. They only say where the favorite came from."""
    s, found = trial.settings, moves(trial.log, trial.settings["delta"])[skip:]
    moved, since = ([getattr(m, name) for m in found if getattr(m, name) is not None] for name in ("moved", "since"))
    return Drag(sum(x >= 1 for x in moved), len(moved), max(moved, default=None), max(since, default=None),
                # Asked this way round, a return that is not a number is below too.
                sum(not m.J >= e["J_ref"] - s["epsilon"] for m, e in zip(found, trial.log[skip:])))


# What the reports share


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|---" * len(header) + "|",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def show(value, form=".2f"):
    if value is None:
        return "-"
    return f"{value:{form}}" if math.isfinite(value) else "not a number"


def loud(value):
    """A distance in units of delta, in bold from where the method itself calls it another behavior."""
    return f"**{show(value)}**" if value is not None and value >= 1 else show(value)


def progress(phase, found):
    """How many of the planned runs there are, and which code they come from."""
    planned, done = jobs(phase.config), [t for t in found if t.outcome]
    running = [f"{title(t.job)}, {t.job.learner} (rounds so far: {len(t.log)})" for t in found if not t.outcome]
    lines = [f"Runs finished: {len(done)} of {len(planned)}."]
    lines += [f"Not finished: {'; '.join(running)}."] if running else []
    lines += [f"Never started: {len(planned) - len(found)}."] if len(planned) > len(found) else []
    commits = collections.Counter(commit for t in found for commit in dict.fromkeys(t.commits))
    code = ", ".join(f"{commit} ({n} run{'s' if n > 1 else ''})" for commit, n in commits.items())
    lines += [f"Code: {code}."] if found else []
    return " ".join(lines)


def benchmark(phase, found):
    """The table that every phase reports (Section 4 of the instructions), with Phase 1's plain learner beside."""
    cells = list(dict.fromkeys(job[:2] for job in jobs(phase.config)))
    plain = experiment.finished(phase.runs.parent / Path(phase.files.config["policies"]).stem)
    results = {job._replace(learner="plain FPO++"): r for job, r in plain.items()
               if job.learner == "fpopp" and job[:2] in cells}
    for t in found:
        if t.outcome:
            seconds, result = np.cumsum([e["seconds"] for e in t.log]).tolist(), t.outcome["result"]
            curve = [{"steps": e["steps"], "seconds": s, "return": e["J"][chosen(e)]} for e, s in zip(t.log, seconds)]
            curve.append({"steps": result["steps"], "seconds": sum(e["seconds"] for e in t.log)
                          + t.outcome["other_seconds"], "return": result["J"]})
            learner = fpopp.config_from_dict(rounds.learner(files_of(phase, t.job.learner), t.job.task))
            results[t.job] = {**t.outcome, "curve": curve, "steps_per_iteration": learner.steps_per_iteration}
    if not any(t.outcome for t in found):
        return ["No run has finished yet.", ""]
    rows = experiment.summarize(dict(sorted(results.items(), key=lambda item: cells.index(item[0][:2]))))
    return ["Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per "
            "round, so convergence is seen a round late at most. Steps and time include all measurements. A run that "
            "was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest "
            "final return in this table.", "", experiment.benchmark_tables(rows)]


def main(script, description, report, check=lambda phase: None):
    """The command line of a phase. `report(phase, found)` gives the text of its report. `check(phase)` raises if
    something is wrong with what only the report reads, which should not turn up after the runs."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", help="train only this one, as JSON")
    parser.add_argument("--task", help="train only this task's runs")
    parser.add_argument("--group", help="train only this group of runs, for a config that has groups")
    parser.add_argument("--no-train", action="store_true", help="only write the report, from the runs there are")
    args = parser.parse_args()
    phase = read(args.config)
    check(phase)
    if args.job:
        return run(phase, experiment.Job(*json.loads(args.job)))
    failed = [] if args.no_train else run_missing(script, args.config, phase, args.task, args.group)
    (REPO / "reports" / f"{phase.name}.md").write_text(report(phase, collect(phase)))
    if failed:
        raise SystemExit("These runs did not get to their end: "
                         + "; ".join(f"{title(job)}, {job.learner}" for job in failed))
