"""What every run in the report of the controls came to: one flat record for each, from its log or from the census."""

import json
import math
import typing
from pathlib import Path

from src.behavior import census
from src.experiments import setup, tie_census, trials
from src.experiments.tables import mean
from src.method import judge

METHOD = "TB-FPO"
PLAIN = {"ppo": "PPO", "fpopp": "FPO++"}
QUALITIES = ("energy_per_distance", "recovery", "friction_return", "payload_return", "routes", "clearance", "solved")


def known(x):
    return x if x is not None and math.isfinite(x) else None


class Verdict(typing.NamedTuple):
    """One comparison: both hidden utilities, the distance in units of delta, and the rival's votes out of M."""
    rival: float | None
    favorite: float | None
    distance: float | None
    votes: int
    M: int
    earned_more: bool


def verdicts(entry, s):
    """What the judge said in a round. An answer that could not be read is no verdict."""
    favorite, utility, found = entry["favorite"], entry.get("utility", {}), []
    for rival, votes in entry.get("votes", {}).items():
        if votes is not None:
            D = known(entry["D"][int(rival)]) if "D" in entry else None
            found.append(Verdict(known(utility.get(rival)), known(utility.get(str(favorite))),
                                 None if D is None else D / s["delta"], votes, s["M"],
                                 entry["J"][int(rival)] > entry["J"][favorite]))
    return found


def read_round(entry, s):
    """What the log says of a round, with radii in units of delta. None is what it does not say or what is no number."""
    utility = entry.get("utility", {})
    found = {name: entry.get(name) for name in ("rho", "realized_radius", "c", "accuracy", "eta", "cosine", "behaviors",
                                                "vendi")}
    found.update(explored=entry.get("landed", {}).get("realized_radius"),
                 utility=utility.get(str(trials.chosen(entry))),
                 share=entry["w"][entry["favorite"]] if entry.get("w") else None)
    found = {name: known(x) for name, x in found.items()}
    for name in ("rho", "realized_radius", "explored"):
        found[name] = None if found[name] is None else found[name] / s["delta"]
    return {**found, "steps": entry["steps"] / 1e6, "calls": entry["total_calls"], "verdicts": verdicts(entry, s),
            "utilities": [u for u in map(known, utility.values()) if u is not None]}


def first_reached(log, y_stop):
    """Rounds, millions of steps and calls until the wanted behavior first was the favorite. Infinity is never."""
    for i, e in enumerate(log):
        if e["utility"] is None:
            return None, None, None
        if e["utility"] >= y_stop:
            return i + 1, e["steps"], e["calls"]
    return (math.inf,) * 3 if log else (None,) * 3


class Band(typing.NamedTuple):
    """From where on a return counts as one of the best, on one task and level. Fixed before any run."""
    top: float
    epsilon: float


def band_of(study, cell):
    try:
        return Band(setup.reference(study.files, *cell), setup.settings(study.files, *cell).epsilon)
    except ValueError:
        return None


def final(seed, J, utility, measured, band, y_stop, slipped=False):
    """A final policy. `below` is whether it earns over epsilon less than the best known return, None if unknown."""
    compared = band is not None and J is not None
    below = slipped or not J >= band.top - band.epsilon if compared else None
    return {"seed": seed, "J": J, "utility": utility, "below": below,
            "wanted": None if below is None or utility is None else utility >= y_stop and not below,
            "shortfall": (band.top - J) / band.epsilon if compared else None,
            **{name: measured.get(name) for name in QUALITIES}}


def finished(trial, band, y_stop):
    """A finished run of an arm. The numbers of its rounds are means."""
    result, log = trial.outcome["result"], [read_round(e, trial.settings) for e in trial.log]
    utility = known(trial.outcome.get("utility"))
    first = dict(zip(("first_round", "first_steps", "first_calls"), first_reached(log, y_stop)))
    means = {name: mean(e[name] for e in log)
             for name in ("rho", "realized_radius", "behaviors", "vendi", "eta", "cosine")}
    return {**final(trial.job.seed, result["J"], utility, trial.outcome.get("measured") or {}, band, y_stop,
                    result["slipped"]),
            **first, **means, "log": log, "rounds": len(log), "steps": result["steps"] / 1e6, "calls": result["calls"],
            "switches": sum(e["installed"] is not None for e in trial.log), "confident": result["stop"] == "confident",
            "accepted": result["acceptable"], "grade": known(result.get("ybar")),
            "given_up": trials.given_up(trial.log, trial.settings),
            "highest_utility": max([u for e in log for u in e["utilities"]] + ([] if utility is None else [utility]),
                                   default=None)}


def baseline(files, job, measured, band, y_stop):
    """The final policy of a plain learner, from what was measured of it."""
    wanted = setup.utility_terms(files.config, job.task)
    try:
        utility = judge.utility(measured, wanted) if wanted and measured else None
    except KeyError:
        utility = None
    return final(job.seed, measured.get("return"), utility, measured, band, y_stop)


def census_runs(study, bands, y_stop):
    """The final policies of the plain learners, by task and level and learner."""
    files, found = study.files, {}
    policies = study.runs.parent / Path(files.config["policies"]).stem
    for job, folder in tie_census.counted(files.census, policies).items():
        if job[:2] not in bands:
            continue
        path = folder / "measure.json"
        measured = json.loads(path.read_text()) if path.exists() else {}
        found.setdefault((job[:2], PLAIN[job.learner]), []).append(
            baseline(files, job, measured, bands[job[:2]], y_stop))
    return found


class Runs(typing.NamedTuple):
    """An arm or plain learner on one task and level. `ends` has a record per finished run, the other lists seeds."""
    cell: tuple
    name: str
    planned: list
    band: Band | None
    ends: list
    going: list = ()
    attainable: bool = True

    @property
    def missing(self):
        return len(self.planned) - len(self.ends)


class Data(typing.NamedTuple):
    """All runs by cell and name."""
    study: trials.Study
    cells: list
    runs: dict
    y_stop: float

    def arm(self, cell, name):
        """The runs of an arm, or None if the study has no such arm on this task or one that wants another behavior."""
        runs = self.runs.get((cell, name))
        return runs if runs and runs.attainable else None

    def arms(self, cell, names):
        return [runs for runs in (self.arm(cell, name) for name in names) if runs]

    @property
    def unattainable(self):
        """The runs in which no attainable behavior is acceptable."""
        return [runs for runs in self.runs.values() if not runs.attainable]


def is_another_task(study, arm):
    """Whether an arm's runs have another hidden utility than the method's, so that no share can have both in it."""
    mine, methods = trials.files_of(study, arm).config, study.files.config
    return any(mine[name] != methods[name] for name in ("utility", "utility_stretch"))


def gather(study, found):
    planned, y_stop = {}, study.files.config["rule"]["y_stop"]
    for job in trials.jobs(study.config):
        planned.setdefault(job[:2], {}).setdefault(job.learner, []).append(job.seed)
    bands = {cell: band_of(study, cell) for cell in planned}
    plain, runs = census_runs(study, bands, y_stop), {}
    for cell, arms in planned.items():
        for learner, name in PLAIN.items():
            seeds = list(range(census.seeds(study.files.census, cell[0], learner)))
            runs[cell, name] = Runs(cell, name, seeds, bands[cell], plain.get((cell, name), []))
        for arm, seeds in arms.items():
            mine = [t for t in found if t.job[:3] == (*cell, arm)]
            runs[cell, arm] = Runs(cell, arm, seeds, bands[cell],
                                   [finished(t, bands[cell], y_stop) for t in mine if t.outcome],
                                   [t.job.seed for t in mine if not t.outcome], not is_another_task(study, arm))
    return Data(study, list(planned), runs, y_stop)
