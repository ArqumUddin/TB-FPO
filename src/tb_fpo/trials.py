"""The runs of Phases 3 to 5: which ones there are, one of them from start to end, and what their reports share.

An arm is one way to run the method: with the push or without it, with a judge or without one. rounds.py
does the training and writes down every round. All that a report says about a run is worked out from that.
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


def read(path, runs=REPO / "runs"):
    """Reads the config of a phase and lays its `changes` over rounds.yaml."""
    config = yaml.safe_load(path.read_text())
    files, changes = rounds.read(path.parent / config["rounds"]), config.get("changes", {})
    rule = changes.get("rule", {})
    # A misspelled name would otherwise change nothing, and nobody would notice.
    unknown = [*(changes.keys() - files.config.keys()), *(rule.keys() - files.config["rule"].keys())]
    if unknown:
        raise ValueError(f"{path} changes {', '.join(unknown)}, which {config['rounds']} does not have")
    merged = {**files.config, **changes, "rule": {**files.config["rule"], **rule}}
    return Phase(path.stem, config, files._replace(config=merged), Path(runs) / path.stem)


def jobs(config, task=None):
    """Every run of a phase, with the arm's name in the place of the learner's."""
    if task not in (None, *config["tasks"]):
        raise ValueError(f"unknown task {task}")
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


class Unpushed:
    """A trainer whose bonus weighs nothing (the control "no push" of Section 7.4).

    The bonus is still worked out and everything else goes on as before. Two runs of which one has
    this trainer therefore differ in the push alone. The round's log does not know about it and
    shows the weight that the push would have had.
    """

    def __init__(self, trainer):
        self.trainer = trainer

    def __getattr__(self, name):
        return getattr(self.trainer, name)

    def iterate(self, state, shares, push):
        return self.trainer.iterate(state, shares, push._replace(weight=jnp.zeros_like(push.weight)))


def prepare(phase, job, folder):
    """What rounds.prepare gives, without the parts that the job's arm does not have."""
    arm, files, judged = phase.config["arms"][job.learner], phase.files, {}
    if not arm["judge"]:
        # A task for which nobody has said yet what the judge wants to see is refused. Here nobody is asked.
        wanted = {**files.config["utility"], job.task: []}
        files, judged = files._replace(config={**files.config, "utility": wanted}), {"judge": NoJudge()}
    run = rounds.prepare(files, job.task, job.rung, job.seed, folder, **judged)
    if not arm["judge"]:
        run.clip = lambda state, k, measured: judge.Clip(math.nan)  # measuring the hidden qualities takes time
    if not arm["push"]:
        run.trainer = Unpushed(run.trainer)
    return run


# One run


def described(phase, job):
    """All that decides how a run goes, for its config.yaml. What belongs to other tasks is left out, as a
    change to it changes nothing here."""
    files, arm, cell = phase.files, phase.config["arms"][job.learner], phase.files.plan["tasks"][job.task]
    config = files.config
    try:
        numbers = dataclasses.asdict(rounds.settings(files, job.task, job.rung))
    except ValueError as error:
        raise ValueError(f"{title(job, seed=False)} cannot be run: {error}") from error
    about = {"job": job._asdict(), "arm": arm, "settings": numbers,
             "learner": cell["learners"]["fpopp"], "push": cell.get("push"),
             "vary_command": cell.get("vary_command", False), "label_dim": config["label_dim"],
             "window": config["window"], "inform_critic": config["inform_critic"][job.task],
             "scales": files.scales[job.task].tolist(), "settle": files.settle[job.task],
             "evaluation": files.plan["evaluation"]}
    if arm["judge"]:
        # How the hidden qualities are measured decides what the simulated judge says.
        about.update(p=config["p"], utility=config["utility"][job.task], measurement={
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
    outcome.update(disturbed(phase, job, act_on),
                   # Of the final policy. The log has it only for the rounds, before the closing stage.
                   utility=trained.clip(types.SimpleNamespace(**policy), policy["label"], None).utility)
    part = folder / "outcome.part"
    part.write_text(json.dumps(outcome, indent=1))
    os.replace(part, folder / "outcome.json")


def run_missing(script, config_path, phase, task=None):
    """Runs what is not finished, each in a process of its own so that its peak memory is its own.
    Returns the jobs that did not get to their end."""
    waiting, folders = [], started(phase)
    for job in jobs(phase.config, task):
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
    settings: dict  # of rounds.Settings, as the run itself wrote them down. Empty if it did not get that far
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
    return [Trial(job, folder, _json(folder / "settings.json", {}), _log(folder), _json(folder / "outcome.json", None),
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
            learner = fpopp.config_from_dict(phase.files.plan["tasks"][t.job.task]["learners"]["fpopp"])
            results[t.job] = {**t.outcome, "curve": curve, "steps_per_iteration": learner.steps_per_iteration}
    if not any(t.outcome for t in found):
        return ["No run has finished yet.", ""]
    rows = experiment.summarize(dict(sorted(results.items(), key=lambda item: cells.index(item[0][:2]))))
    return ["Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per "
            "round, so convergence is seen a round late at most. Steps and time include all measurements. A run that "
            "was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest "
            "final return in this table.", "", experiment.benchmark_tables(rows)]


def main(script, description, report):
    """The command line of a phase. `report(phase, found)` gives the text of its report."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", help="train only this one, as JSON")
    parser.add_argument("--task", help="train only this task's runs")
    parser.add_argument("--no-train", action="store_true", help="only write the report, from the runs there are")
    args = parser.parse_args()
    phase = read(args.config)
    if args.job:
        return run(phase, experiment.Job(*json.loads(args.job)))
    failed = [] if args.no_train else run_missing(script, args.config, phase, args.task)
    (REPO / "reports" / f"{phase.name}.md").write_text(report(phase, collect(phase)))
    if failed:
        raise SystemExit("These runs did not get to their end: "
                         + "; ".join(f"{title(job)}, {job.learner}" for job in failed))
