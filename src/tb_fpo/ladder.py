"""The report of Phase 6: the reward ladder, the controls, and the four claims (Section 7 of the proposal).

Every sentence that judges a result is worked out from the numbers. Two things count as different only if their 95%
intervals are apart, and only if no run of either is missing. Everything else "cannot be told".
"""

import collections
import json
import math
import typing
from pathlib import Path

import numpy as np
from scipy.stats import binom

from tb_fpo import census, experiment, judge, measure, rounds, schedule, trials
from tb_fpo.trials import table

METHOD = "TB-FPO"
PLAIN = {"ppo": "PPO", "fpopp": "FPO++"}  # the learners of Phase 1, as they are called here
REFERENCE = "FPO++"  # the plain learner with the method's policy class. No comparison crosses classes

# The arms that a claim or a section of this report needs, as configs/phase_6.yaml calls them.
NO_PUSH, NO_GATE, COIN, ORACLE = "no push", "no gate", "coin", "oracle"
UNDIRECTED, NO_SCOUT, RANDOM = "undirected", "no scout", "random direction"
IMMEDIATE, LAST = "immediate commitment", "choose last"
CONTROLS = (METHOD, NO_PUSH, NO_GATE, COIN, ORACLE, UNDIRECTED, NO_SCOUT, RANDOM, IMMEDIATE, LAST)

# How many terms the reward has on each rung, counted in docs/TASKS.md. Only describes, and decides nothing.
_TERMS = {"walker": {1: 1, 2: 3, 3: 3}, "quadruped": {1: 2, 2: 5, 3: 14}, "push_t": 3, "xarm_reach": 2, "point_mass": 1}

EDGES = (1, 2, 4)  # of the distance between two behaviors, in units of delta. Those of judge_check.yaml


def terms(task, rung):
    return _TERMS[task][rung] if rung else _TERMS[task]


# What was recorded. Every name in a log, an outcome or a config is read in one of these functions and nowhere else.
# None means that it was not recorded, which is never the same as zero.


def known(x):
    return x if x is not None and math.isfinite(x) else None


def favorite_utility(entry):
    """The hidden utility of the favorite that a round leaves behind."""
    return known(entry.get("utility", {}).get(str(trials.chosen(entry))))


def wanted_is_favorite(entry, y_stop):
    if entry.get("favorite_is_wanted") is not None:
        return entry["favorite_is_wanted"]
    utility = favorite_utility(entry)
    return None if utility is None else utility >= y_stop


def realized_radius(entry):
    """From the favorite to the farthest label, at the end of a round."""
    return known(entry.get("realized_radius"))


def explored_radius(entry):
    """The same where exploring ended, before everybody settled."""
    return known(entry.get("landed", {}).get("realized_radius"))


def scheduled_radius(entry):
    return known(entry.get("rho"))


def accuracy(entry):
    return known(entry.get("accuracy"))


def directedness(entry):
    return known(entry.get("eta"))


def cosine(entry):
    """Between the direction model and the true direction from the favorite to the wanted behavior."""
    return known(entry.get("cosine"))


def confidence(entry):
    return known(entry.get("c"))


def favorite_share(entry):
    return known(entry["w"][entry["favorite"]]) if entry.get("w") else None


def behaviors_held(entry):
    return known(entry.get("behaviors"))


def vendi(entry):
    return known(entry.get("vendi"))


def quality(outcome):
    """What measure.measurer gives for the final policy. Empty if it was not kept."""
    return outcome.get("measured") or {}


def judge_of(phase, arm):
    """p of an arm, the share of single answers that are right, and everything else that the arm is."""
    arm = phase.config["arms"][arm]
    changes = dict(arm.get("changes", {}))
    return changes.pop("p", phase.files.config["p"]), {**arm, "changes": changes}


class Verdict(typing.NamedTuple):
    """One comparison of a rival with the favorite."""
    rival: float | None  # hidden utility
    favorite: float | None
    distance: float | None  # in units of delta
    votes: int  # for the rival
    M: int
    earned_more: bool  # whether the rival did, which is what return alone would go by


def verdicts(trial):
    """All that the judge said in a run. An answer that could not be read is no verdict."""
    s, found = trial.settings, []
    for e in trial.log:
        for j, v in e.get("votes", {}).items():
            if v is not None:
                D = known(e["D"][int(j)]) if "D" in e else None
                utility = e.get("utility", {})
                found.append(Verdict(known(utility.get(j)), known(utility.get(str(e["favorite"]))),
                                     None if D is None else D / s["delta"], v, s["M"],
                                     e["J"][int(j)] > e["J"][e["favorite"]]))
    return found


def allowance(entry, s):
    """e = beta (K - 1), the most that a challenger may pay for its place. Without the push, what it would have been."""
    beta = entry.get("beta") or schedule.weight(entry["x"], s["epsilon"], s["e_max"], s["K"])
    return beta * (s["K"] - 1)


def given_up(trial):
    """What the challengers gave up while exploring, as a share of the allowance. Median over all rounds."""
    shares = []
    for e in trial.log:
        if "landed" in e and "x" in e and math.isfinite(e["J_ref"]):
            lacks = [e["J_ref"] - J for k, J in enumerate(e["landed"]["J"]) if k != e["favorite"]]
            shares += [x / allowance(e, trial.settings) for x in lacks]
    shares = [x for x in shares if math.isfinite(x)]
    return float(np.median(shares)) if shares else None


class First(typing.NamedTuple):
    """What it took until the wanted behavior was the favorite for the first time. Infinite if it never was."""
    rounds: float | None
    steps: float | None  # of the simulator, in millions
    calls: float | None


def first_reached(trial, y_stop):
    found = [wanted_is_favorite(e, y_stop) for e in trial.log]
    if True not in found:
        return First(*[None if None in found or not found else math.inf] * 3)
    i = found.index(True)
    # A round before it that says nothing could have been the first one.
    e = trial.log[i]
    return First(*[None] * 3) if None in found[:i] else First(i + 1, e["steps"] / 1e6, e["total_calls"])


def over_rounds(trial, read):
    values = [x for x in map(read, trial.log) if x is not None]
    return float(np.mean(values)) if values else None


# Intervals


class Interval(typing.NamedTuple):
    """A number with its 95% interval."""
    low: float
    middle: float | None
    high: float
    n: int  # what it was worked out from
    of: int  # and how many there were, with those that did not record it
    hits: int | None = None  # for a share


def rate(hits, n, of=None):
    """A share with Wilson's interval. Unlike the usual one it has a width at 0 and at 1 too."""
    of = n if of is None else of
    if not n:
        return Interval(0.0, None, 1.0, 0, of, 0)
    z, share = 1.959964, hits / n
    center, half = share + z**2 / (2 * n), z * math.sqrt(share * (1 - share) / n + z**2 / (4 * n**2))
    low, high = ((center + side * half) / (1 + z**2 / n) for side in (-1, 1))
    # Rounding can take the two ends just past 0 and 1.
    return Interval(0.0 if hits == 0 else low, share, 1.0 if hits == n else high, n, of, hits)


def typical(values):
    """The median with its interval from ranks, which asks nothing of the numbers but their order.

    That is why a run that never got there can be in it, as infinity. A mean over the others would look the better
    the more runs had failed. Below 6 values no such interval has 95%, and it is then without limits.
    """
    x = sorted(v for v in values if v is not None and not math.isnan(v))
    if not x:
        return Interval(-math.inf, None, math.inf, 0, len(values))
    rank = int(binom.ppf(0.025, len(x), 0.5))
    low, high = (x[rank - 1], x[-rank]) if rank else (-math.inf, math.inf)
    return Interval(low, float(np.median(x)), high, len(x), len(values))


def above(a, b):
    """Whether a is above b: True, False if it is below, and None if the intervals overlap."""
    return True if a.low > b.high else False if a.high < b.low else None


def number(x, form):
    return "never" if x == math.inf else f"{x:{form}}"


def show(x, form=".2f"):
    if x.middle is None:
        return "not recorded" if x.of else "-"
    text = number(x.middle, form)
    text += f" ({number(x.low, form)} to {number(x.high, form)})" if x.low > -math.inf else " (too few runs)"
    return text + (f", {x.n} of {x.of} recorded" if x.n < x.of else "")


def show_rate(x):
    return f"{100 * x.middle:.0f}% ({x.hits} of {x.n}), {100 * x.low:.0f}% to {100 * x.high:.0f}%" if x.n else "-"


# The runs


class End(typing.NamedTuple):
    """What is known of one final policy."""
    seed: int
    J: float | None
    utility: float | None
    quality: dict
    slipped: bool = False


class Runs(typing.NamedTuple):
    """All runs of one arm or plain learner on one task and rung."""
    cell: tuple
    name: str
    planned: list  # seeds
    ends: list  # one End per finished run
    trials: list  # the finished ones. A plain learner has none
    going: list  # and those that are not finished

    @property
    def missing(self):
        return len(self.planned) - len(self.ends)


class Band(typing.NamedTuple):
    """From where on a return counts as one of the best, on one task and rung. Fixed before any run."""
    top: float
    epsilon: float


class Data(typing.NamedTuple):
    phase: trials.Phase
    cells: list  # (task, rung)
    runs: dict  # Runs by cell and name
    bands: dict  # by cell, None without a reference return
    y_stop: float
    unacceptable: dict  # Runs by cell and arm, of the version of a task in which nothing attainable is acceptable.
    # They are kept apart, as there is no wanted behavior in it that a PrefRate could count

    def arm(self, cell, name):
        """The runs of an arm, or None if the phase has no such arm on this task."""
        return self.runs.get((cell, arm_called(self.phase, name)))


def arm_called(phase, name):
    plain = lambda x: x.lower().replace("_", " ").replace("-", " ")
    return next((arm for arm in phase.config["arms"] if plain(arm) == plain(name)), None)


def is_another_task(phase, arm):
    """Whether an arm's runs have another hidden utility than the method's, so that no share can have both in it."""
    mine, methods = trials.files_of(phase, arm).config, phase.files.config
    return any(mine[name] != methods[name] for name in ("utility", "utility_stretch"))


def title(cell):
    return trials.title(experiment.Job(*cell, "", 0), seed=False)


def band(phase, cell):
    try:
        epsilon = rounds.settings(phase.files, *cell).epsilon
    except ValueError:  # the reference return is not filled in yet
        return None
    top = phase.files.config["reference_return"][cell[0]]
    return Band(top[cell[1]] if isinstance(top, dict) else top, epsilon)


def plain_ends(phase):
    """The final policies of the census, by task and rung and learner."""
    folder, found = phase.runs.parent / Path(phase.files.config["policies"]).stem, {}
    for path in sorted(folder.glob("*/result.json")):
        job = experiment.Job(**json.loads(path.read_text())["job"])
        if job.seed >= census.seeds(phase.files.census, job.task, job.learner):
            continue
        kept, wanted = path.parent / "measure.json", phase.files.config["utility"][job.task]
        measured = json.loads(kept.read_text()) if kept.exists() else {}
        try:
            utility = judge.utility(measured, wanted) if wanted and measured else None
        except KeyError:  # measured before this quantity was added
            utility = None
        found.setdefault((job[:2], PLAIN[job.learner]), {})[job.seed] = End(job.seed, measured.get("return"), utility,
                                                                            measured)
    return {key: list(ends.values()) for key, ends in found.items()}


def arm_end(trial):
    result = trial.outcome["result"]
    return End(trial.job.seed, result["J"], known(trial.outcome.get("utility")), quality(trial.outcome),
               result["slipped"])


def gather(phase, found):
    planned = trials.jobs(phase.config)
    cells, plain, runs = list(dict.fromkeys(job[:2] for job in planned)), plain_ends(phase), {}
    mine, unacceptable = {}, {}
    for t in found:
        mine.setdefault((t.job[:2], t.job.learner), []).append(t)
    for cell in cells:
        for learner, name in PLAIN.items():
            seeds = list(range(census.seeds(phase.files.census, cell[0], learner)))
            runs[cell, name] = Runs(cell, name, seeds, plain.get((cell, name), []), [], [])
        for arm in dict.fromkeys(job.learner for job in planned if job[:2] == cell):
            done, going = ([t for t in mine.get((cell, arm), []) if bool(t.outcome) is over] for over in (True, False))
            kept = unacceptable if is_another_task(phase, arm) else runs
            kept[cell, arm] = Runs(cell, arm, [j.seed for j in planned if j[:3] == (*cell, arm)],
                                   [arm_end(t) for t in done], done, going)
    # y_stop is that of the phase, so that the wanted behavior is the same one for every arm.
    return Data(phase, cells, runs, {cell: band(phase, cell) for cell in cells},
                phase.files.config["rule"]["y_stop"], unacceptable)


def below(end, band):
    """Whether a final policy earns more than epsilon less than the best known return."""
    # A favorite of the same run may have earned more than the census ever saw, and then that is the best known one.
    # Asked this way round, a return that is not a number is below too.
    return end.slipped or not end.J >= band.top - band.epsilon


def prefrate(data, runs):
    """The share of finished runs that end in the wanted behavior, inside the band."""
    if (runs.cell, runs.name) in data.unacceptable:
        raise ValueError(f"there is no wanted behavior for {runs.name}, and so no PrefRate")
    limits = data.bands[runs.cell]
    told = [e for e in runs.ends if limits and e.J is not None and e.utility is not None]
    return rate(sum(e.utility >= data.y_stop and not below(e, limits) for e in told), len(told), len(runs.ends))


def show_prefrate(data, runs):
    x, text = prefrate(data, runs), []
    if x.n:
        text = [show_rate(x)] + ([f"{x.of - x.n} not known"] if x.n < x.of else [])
    elif x.of:
        text = ["not known" if data.bands[runs.cell] else "not known without a reference return"]
    else:
        text = ["no run yet"]
    return ", ".join(text + ([f"{runs.missing} missing"] if runs.missing else []))


def per_run(runs, read):
    """`read` of every finished run, as a median."""
    return typical([read(t) for t in runs.trials])


def firsts(data, runs):
    return [first_reached(t, data.y_stop) for t in runs.trials]


def show_firsts(first):
    return [show(typical([getattr(f, what) for f in first]), ".3g") for what in First._fields]


def total_steps(runs):
    return per_run(runs, lambda t: t.outcome["result"]["steps"] / 1e6)


def total_calls(runs):
    return per_run(runs, lambda t: t.outcome["result"]["calls"])


def returns(runs):
    return typical([e.J for e in runs.ends])


# The reward ladder


class Quality(typing.NamedTuple):
    name: str
    header: str
    words: str  # for a sentence
    form: str
    more_is_better: bool


# The return on another floor and the one with a payload are one measure with two numbers.
ROBOT = [Quality("energy_per_distance", "Energy per distance (J/m)", "energy per distance", ".0f", False),
         Quality("recovery", "Recovers from a push", "recovery from a push", ".2f", True),
         Quality("friction_return", "Return, changed friction", "return on changed friction", ".1f", True),
         Quality("payload_return", "Return, payload", "return with a payload", ".1f", True)]
SCENE = [Quality("clearance", "Closest to the fragile item (m)", "clearance", ".2f", True),
         Quality("solved", "Solved", "share solved", ".2f", True)]


def measured(runs, name):
    return typical([e.quality.get(name) for e in runs.ends])


def _routes(runs):
    """The commonest route of every final policy."""
    each = [max(e.quality["routes"], key=e.quality["routes"].get) for e in runs.ends if e.quality.get("routes")]
    said = ", ".join(f"{route} {n}" for route, n in collections.Counter(each).most_common())
    return said or ("not recorded" if runs.ends else "-")


def ladder_table(data, task):
    robot = task in measure.ROBOTS
    columns, rows = ROBOT if robot else SCENE, []
    for cell in (c for c in data.cells if c[0] == task):
        for name in (*PLAIN.values(), METHOD):
            runs = data.arm(cell, METHOD) if name == METHOD else data.runs[cell, name]
            if runs is None:
                continue
            first = firsts(data, runs)
            reached = [f.rounds for f in first if f.rounds is not None]
            once = (f"{sum(map(math.isfinite, reached))} of {len(reached)}" if reached
                    else "not recorded" if first else "-")
            rows.append([cell[1] or "standard", name, terms(*cell), show_prefrate(data, runs),
                         *([] if robot else [_routes(runs)]), *(show(measured(runs, q.name), q.form) for q in columns),
                         once, *show_firsts(first)])
    return table(["Rung", "Learner", "Reward terms", "PrefRate", *([] if robot else ["Routes"]),
                  *(q.header for q in columns), "Wanted one was once the favorite", "Rounds until then",
                  "Million steps until then", "Judge's calls until then"], rows)


def _lacking(*groups):
    return any(runs is None or runs.missing for runs in groups)


def _and(names):
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def ladder_outcomes(data, task):
    """The three outcomes that Section 7.3 names, for a task with rungs."""
    rungs = {cell[1]: data.arm(cell, METHOD) for cell in data.cells if cell[0] == task and cell[1]}
    if set(rungs) != {1, 2, 3}:
        return []
    reference, light = data.runs[(task, 3), REFERENCE], data.runs[(task, 2), REFERENCE]
    lines, unknown = [], "cannot be told, as runs are missing."
    for rung in (1, 2):
        said = {True: [], False: [], None: []}
        for q in ROBOT:
            more = above(measured(rungs[rung], q.name), measured(reference, q.name)) if rungs[rung] else None
            said[more if more is None or q.more_is_better else not more].append(q.words)
        told = " and ".join(f"{word} in {_and(said[answer])}" for word, answer in (("better", True), ("worse", False))
                            if said[answer])
        rest = f"othing can be told about {_and(said[None])}, as the intervals overlap." if said[None] else ""
        told = f"the method is {told}.{' N' + rest if rest else ''}" if told else "n" + rest
        lines.append(f"- Replacement, {task}, rung {rung}: " + (
            unknown if _lacking(rungs[rung], reference) else f"next to the plain {REFERENCE} on rung 3 {told}"))
    sooner = {True: "reached sooner on rung 2 than on rung 1.", False: "reached later on rung 2 than on rung 1.",
              None: "not known to be reached sooner or later on rung 2 than on rung 1, as the intervals overlap."}
    one, two = (typical([f.rounds for f in firsts(data, rungs[r])]) if rungs[r] else None for r in (1, 2))
    lines.append(f"- Speed-up from light shaping, {task}: " + (
        unknown if _lacking(rungs[1], rungs[2]) else f"the wanted behavior is {sooner[above(one, two)]}"))
    hit = prefrate(data, light)
    missed = show_rate(rate(hit.n - hit.hits, hit.n))
    lines.append(f"- Residual need, {task}: " + (unknown if _lacking(light) or not hit.n else (
        f"the share of runs in which the plain {REFERENCE} on rung 2 missed the wanted behavior is {missed}.")))
    return lines


# The controls


def switches(trial):
    return sum(e["installed"] is not None for e in trial.log)


def shortfall(data, runs):
    """How far the final returns are below the census's top return, in units of epsilon."""
    limits = data.bands[runs.cell]
    return typical([None if e.J is None or limits is None else (limits.top - e.J) / limits.epsilon for e in runs.ends])


def in_delta(read):
    """The mean over a run's rounds of a distance, in units of delta."""
    def number(trial):
        value = over_rounds(trial, read)
        return None if value is None else value / trial.settings["delta"]
    return number


def has_controls(data, cell):
    return any(data.arm(cell, name) for name in data.phase.config["arms"] if name != METHOD)


def controls_table(data, cell):
    rows = []
    for arm in data.phase.config["arms"]:
        runs = data.runs.get((cell, arm))
        if runs:
            rows.append([arm, show_prefrate(data, runs), show(shortfall(data, runs)), show(total_calls(runs), ".0f"),
                         show(per_run(runs, switches), ".0f"), show(total_steps(runs), ".3g"),
                         f"{sum(t.outcome['result']['stop'] == 'confident' for t in runs.trials)} of "
                         f"{len(runs.trials)}",
                         *(show(per_run(runs, in_delta(f))) for f in (scheduled_radius, realized_radius))])
    return table(["Arm", "PrefRate", "Return shortfall", "Judge's calls", "Switches", "Million steps",
                  "Stopped as confident", "Scheduled radius", "Realized radius"], rows)


def _same_but_for_p(phase, name):
    """The arms that differ from this one in the judge's accuracy only, by that accuracy."""
    name = arm_called(phase, name)
    if not name:
        return {}
    found = {arm: judge_of(phase, arm) for arm in phase.config["arms"]}
    # The arm itself comes last, so that it is the one that counts if another one has the same p.
    return {found[arm][0]: arm for arm in [*found, name] if found[arm][1] == found[name][1]}


def sweep_table(data):
    swept = {name: _same_but_for_p(data.phase, name) for name in (METHOD, IMMEDIATE)}
    accuracies = sorted({p for arms in swept.values() for p in arms}, reverse=True)
    if len(accuracies) < 2:
        return ["This phase has the judge at one accuracy only.", ""]

    # Only the method has a coin, so the two fall from and to the accuracies that both have.
    shared = [p for p in accuracies if all(p in arms for arms in swept.values() if arms)]
    rows = []
    for cell in data.cells:
        for name, arms in swept.items():
            runs = {p: data.runs[cell, arm] for p, arm in arms.items() if (cell, arm) in data.runs}
            ends = [runs[p] for p in shared if p in runs]
            if len(ends) < 2:
                continue
            best, worst = ends[0], ends[-1]
            lower = None if _lacking(best, worst) else above(prefrate(data, best), prefrate(data, worst))
            rows.append([title(cell), name, *(show_prefrate(data, runs[p]) if p in runs else "-" for p in accuracies),
                         {True: "lower", False: "higher", None: "cannot be told"}[lower]])
    return table(["Task", "Arm", *(f"p = {p:g}" for p in accuracies),
                  f"At p = {min(shared, default=0):g} against {max(shared, default=0):g}"], rows)


# The schedule of the radius


def _radius(phase, arm):
    """rho_max, rho_min, n_0 and whether the radius is scheduled, and everything else that the arm is."""
    config, judged = trials.files_of(phase, arm).config, phase.config["arms"][arm]["judge"]
    rest = {**config, "rho_max": None, "rho_min": None, "rule": {**config["rule"], "n0": None, "radius": None}}
    return (config["rho_max"], config["rho_min"], config["rule"]["n0"], config["rule"]["radius"]), (rest, judged)


def radius_arms(phase):
    """The method, and the arms that differ from it in nothing but the schedule of the radius."""
    method = arm_called(phase, METHOD)
    if not method:
        return []
    numbers, rest = _radius(phase, method)
    found = {arm: _radius(phase, arm) for arm in phase.config["arms"]}
    return [arm for arm, (mine, others) in found.items() if arm == method or others == rest and mine != numbers]


def radius_table(data):
    rows, arms = [], radius_arms(data.phase)
    until = lambda runs: typical([f.rounds for f in firsts(data, runs)])
    for cell in data.cells:
        here = [arm for arm in arms if (cell, arm) in data.runs]
        for arm in here if len(here) > 1 else []:
            runs, method, numbers = data.runs[cell, arm], data.arm(cell, METHOD), _radius(data.phase, arm)[0][:3]
            against = "-"
            if runs is not method:
                more = None if method is None or _lacking(runs, method) else above(
                    prefrate(data, runs), prefrate(data, method))
                against = {True: "higher", False: "lower", None: "cannot be told"}[more]
            rows.append([title(cell), arm, *(f"{x:g}" for x in numbers), show_prefrate(data, runs), against,
                         show(until(runs)), show(total_steps(runs), ".3g"),
                         show(per_run(runs, lambda t: over_rounds(t, behaviors_held))),
                         *(show(per_run(runs, in_delta(f))) for f in (scheduled_radius, realized_radius))])
    if not rows:
        return ["This phase does not sweep the radius.", ""]
    return table(["Task", "Arm", "rho_max", "rho_min", "n_0", "PrefRate", "PrefRate against the method",
                  "Rounds until the wanted one", "Million steps", "Behaviors held", "Scheduled radius",
                  "Realized radius"], rows)


# The stopping rule


def accepted(trial):
    """Whether a finished run took its favorite for good enough, when it was confident or when its budget was spent."""
    return trial.outcome["result"]["acceptable"]


def highest_utility(runs):
    """Of all behaviors that the judge was ever shown in these runs, and of the final ones."""
    shown = [u for t in runs.trials for e in t.log for u in map(known, e.get("utility", {}).values()) if u is not None]
    return max([*shown, *(e.utility for e in runs.ends if e.utility is not None)], default=None)


def stopping_lines(data):
    """Honest failures against false acceptances, one sentence for every task that has such a version."""
    lines = []
    for (cell, _), runs in data.unacceptable.items():
        n, false = len(runs.trials), sum(map(accepted, runs.trials))
        plural = lambda count, words: f"{count} {words}{'' if count == 1 else 's'}"
        told = (f"{plural(n - false, 'honest failure')} and {plural(false, 'false acceptance')} in "
                f"{plural(n, 'finished run')}." if n else "no run has finished yet.")
        lines.append(f"- {title(cell)}: {told}" + (
            f" {plural(runs.missing, 'run')} {'is' if runs.missing == 1 else 'are'} missing." if runs.missing else ""))
    return lines


def attainable(data):
    """A warning if the version does not do what it is there for."""
    lines = []
    for (cell, _), runs in data.unacceptable.items():
        best = highest_utility(runs)
        if best is not None and best >= data.y_stop:
            lines += [f"**On {title(cell)} a behavior with a hidden utility of {best:.2f} could be attained after all, "
                      f"and {data.y_stop:g} is acceptable. Its runs do not test the stopping rule.**", ""]
    return lines


def stopping_table(data):
    rows = []
    for (cell, _), version in data.unacceptable.items():
        for runs in filter(None, (version, data.arm(cell, METHOD))):
            took, n, best = sum(map(accepted, runs.trials)), len(runs.trials), highest_utility(runs)
            grade = per_run(runs, lambda t: known(t.outcome["result"].get("ybar")))
            rows.append([title(cell), runs.name, show_rate(rate(n - took, n)), show_rate(rate(took, n)), show(grade),
                         "-" if best is None else f"{best:.2f}", show(per_run(runs, lambda t: len(t.log)), ".0f"),
                         show(total_steps(runs), ".3g")])
    return table(["Task", "Arm", "Stopped without accepting", "Accepted one", "Mean grade at the end",
                  "Highest hidden utility seen", "Rounds", "Million steps"], rows)


def stopping(data):
    if not data.unacceptable:
        return ["This phase has no such version.", ""]
    return [*stopping_lines(data), "", *attainable(data), *stopping_table(data)]


# The four claims


class Finding(typing.NamedTuple):
    """Whether a claim held on one task and rung."""
    held: bool | None
    why: str = ""  # it cannot be told


def findings(data, names, parts):
    """What became of a claim wherever one of its controls is planned. The first of `names` is the method."""
    return {cell: finding(data, cell, names, parts) for cell in data.cells
            if any(data.arm(cell, name) for name in names[1:])}


def finding(data, cell, names, parts):
    """A claim holds if every part of it does, and fails if one is the other way round.

    `names` are the arms that it compares, and `parts(*runs)` gives True, False or None for each part.
    """
    groups = [data.arm(cell, name) for name in names]
    lost = [name for name, runs in zip(names, groups) if runs is None]
    if lost:
        return Finding(None, " and ".join(f"`{name}`" for name in lost) + (" is" if len(lost) == 1 else " are")
                       + " not planned there")
    if _lacking(*groups):
        return Finding(None, "runs are missing")
    found = parts(*groups)
    return Finding(False) if False in found else Finding(True) if all(found) else Finding(None, "the intervals overlap")


def sentence(found):
    """Whether a claim held, on all tasks together. `found` has a Finding per task and rung."""
    # docs/TASKS.md calls the point mass a check and no result.
    check, counted = found.get(CHECK), {cell: f for cell, f in found.items() if cell != CHECK}
    if not found:
        return "It cannot be told, as no control for it is planned."
    said = _on_all(counted) if counted else "It cannot be told, as no task here counts as a result."
    return said + (f" The point mass is only a check, and there it {_OUTCOMES[check.held]}"
                   f"{f' ({check.why})' if check.why else ''}." if check else "")


CHECK = ("point_mass", None)
_OUTCOMES = {True: "held", False: "did not hold", None: "cannot be told"}


def _on_all(counted):
    names = lambda cells: "; ".join(map(title, cells))
    held, failed = ([c for c, f in counted.items() if f.held is answer] for answer in (True, False))
    reasons = {}
    for cell, f in counted.items():
        if f.held is None:
            reasons.setdefault(f.why, []).append(cell)
    open_ones = " and ".join(f"on {names(cells)} ({why})" for why, cells in reasons.items())
    if not held and not failed:
        return f"It cannot be told {open_ones}."
    parts = ([f"held on {names(held)}"] if held else []) + ([f"did not hold on {names(failed)}"] if failed else [])
    parts += [f"cannot be told {open_ones}"] if open_ones else []
    return "The claim " + " and ".join(parts) + "."


def shifted(x, by):
    return x._replace(low=x.low + by, high=x.high + by)


def _arms(data, cell, names):
    """The runs that stand below each other in the table of a claim. None where there is nothing to compare."""
    runs = [runs for runs in (data.arm(cell, name) for name in names) if runs]
    return runs if len(runs) > 1 else []


def repulsion(data):
    """More behaviors inside the tie band, at a bounded cost in return."""
    held = lambda runs: per_run(runs, lambda t: over_rounds(t, behaviors_held))

    def parts(on, off):
        return [above(held(on), held(off)), above(rate(1, 1)._replace(low=1.0, high=1.0), per_run(on, given_up))]
    rows = [[title(cell), runs.name, show(held(runs)), show(per_run(runs, lambda t: over_rounds(t, vendi))),
             show(per_run(runs, given_up)), show(shortfall(data, runs))]
            for cell in data.cells for runs in _arms(data, cell, (METHOD, NO_PUSH, NO_GATE))]
    return (findings(data, (METHOD, NO_PUSH), parts),
            table(["Task", "Arm", "Behaviors held", "Vendi score", "Given up while exploring", "Return shortfall"],
                  rows))


class Score(typing.NamedTuple):
    """How often the judge, and what it is compared with, named the better one of two behaviors."""
    right: Interval
    one_answer: Interval
    by_return: Interval
    draws: int
    equal: int  # pairs without a better one. They are in none of the others


def score(found):
    told = [v for v in found if v.rival is not None and v.favorite is not None]
    apart = [v for v in told if v.rival != v.favorite]
    better = lambda v: v.rival > v.favorite
    n = len(apart)
    return Score(rate(sum(v.votes != v.M / 2 and (v.votes > v.M / 2) == better(v) for v in apart), n),
                 rate(sum(v.votes if better(v) else v.M - v.votes for v in apart), sum(v.M for v in apart)),
                 rate(sum(v.earned_more == better(v) for v in apart), n),
                 sum(v.votes == v.M / 2 for v in apart), len(told) - n)


def _all_verdicts(runs):
    return [v for t in runs.trials for v in verdicts(t)]


def selection(data):
    """The judge picks the behavior that is better on what the reward never measured."""
    def parts(with_judge, coin):
        judged, guessed = (score(_all_verdicts(runs)) for runs in (with_judge, coin))
        return [above(judged.right, guessed.right), above(judged.right, judged.by_return)]

    def cells(s):
        return [s.right.n, show_rate(s.right), s.draws, show_rate(s.one_answer), show_rate(s.by_return)]
    header = ["Verdicts", "Named the better one", "Draws", "One answer alone", "Return alone"]
    rows = []
    for cell in data.cells:
        for runs in _arms(data, cell, (METHOD, COIN, ORACLE)):
            s = score(_all_verdicts(runs))
            rows.append([title(cell), runs.name, *cells(s), s.equal, show_prefrate(data, runs)])
    far = [v for cell in data.cells if data.arm(cell, METHOD) for v in _all_verdicts(data.arm(cell, METHOD))]
    by_distance = []
    for low, high in zip(EDGES, (*EDGES[1:], math.inf)):
        some = [v for v in far if v.distance is not None and low <= v.distance < high]
        by_distance.append([f"{low} to {high} delta" if high < math.inf else f"{low} delta or more",
                            *cells(score(some))])
    lines = [*table(["Task", "Arm", *header, "Equally good", "PrefRate"], rows),
             "The same verdicts of the method on all tasks together, by the distance between the two behaviors. This "
             "cannot show that the judge is more reliable on pairs that are far apart, as the simulated one is wrong "
             "equally often at every distance. It shows which pairs the search made.", "",
             *table(["Distance", *header], by_distance)]
    return findings(data, (METHOD, COIN), parts), lines


def direction(data):
    """Past verdicts lead to the wanted behavior in fewer rounds than an undirected ring."""
    until = lambda runs: typical([f.rounds for f in firsts(data, runs)])
    rows = []
    for cell in data.cells:
        for runs in _arms(data, cell, (METHOD, UNDIRECTED, NO_SCOUT, RANDOM)):
            first = firsts(data, runs)
            rows.append([title(cell), runs.name, *show_firsts(first),
                         show(per_run(runs, lambda t: over_rounds(t, directedness))),
                         show(per_run(runs, lambda t: over_rounds(t, cosine)))])
    return (findings(data, (METHOD, UNDIRECTED), lambda on, off: [above(until(off), until(on))]),
            table(["Task", "Arm", "Rounds until the wanted one", "Million steps until then", "Judge's calls until then",
                   "Directedness", "Cosine with the true direction"], rows))


def commitment(data):
    """One policy ends in the chosen behavior, cheaply, although the judge errs."""
    def parts(gradual, at_once, last):
        # Cheaper is no merit if it finds the wanted behavior less often than choosing last does.
        worse = above(prefrate(data, gradual), prefrate(data, last)) is False
        return [above(prefrate(data, gradual), prefrate(data, at_once)),
                False if worse else above(total_steps(last), total_steps(gradual))]
    rows = [[title(cell), runs.name, show_prefrate(data, runs), show(total_steps(runs), ".3g"),
             show(total_calls(runs), ".0f"), show(per_run(runs, switches), ".0f"),
             show(per_run(runs, lambda t: over_rounds(t, behaviors_held)))]
            for cell in data.cells for runs in _arms(data, cell, (METHOD, IMMEDIATE, LAST))]
    return (findings(data, (METHOD, IMMEDIATE, LAST), parts),
            table(["Task", "Arm", "PrefRate", "Million steps", "Judge's calls", "Switches", "Behaviors held"], rows))


CLAIMS = {
    "Repulsion": (repulsion, """With the push, the labels hold more distinct behaviors inside the tie band than without
it, and challengers pay less for that than the allowance beta (K - 1). It holds if both are so. `Behaviors held` is the
mean over a run's rounds. `Given up while exploring` is how far challengers were below the best return of any favorite
when exploring ended, as a share of the allowance, so 1 is all that they may pay. Without the push it shows what they
lack for other reasons, since a label that has not learned the task yet earns less too. `no gate` has the push and
nothing that guards the return."""),
    "Selection": (selection, """The judge names the behavior that is better on what the reward never measured. It holds
if more of its verdicts are right than those of a coin, and more than if the higher return had been taken on the same
pairs. `One answer alone` is how often a single answer is right, which is the same with M = 1 in place of M = 4. A draw
names nobody and keeps the favorite, so it is not counted as right. Pairs that are equally good have no better one and
are only counted. The intervals take verdicts as independent, although those of one run are not quite."""),
    "Direction": (direction, """Past verdicts lead challengers to the wanted behavior in fewer rounds than an undirected
ring does. It holds if that is so against `undirected`. `no scout` and `random direction` show which part did it. A run
that never got there counts as slower than all others."""),
    "Commitment": (commitment, """One policy ends in the chosen behavior, cheaply, although the judge errs. It holds if
the PrefRate is above that of committing at the first verdict, and if it takes fewer simulator steps than choosing last
without a lower PrefRate. The steps are those of the whole run. The section on the judge's accuracy has the same for a
judge that errs more."""),
}


# Round by round


def _lowest_to_highest(values, form=".2f"):
    """For a few runs at one round, where an interval would say nothing."""
    x = [v for v in values if v is not None]
    return f"{np.median(x):{form}} ({min(x):{form}} to {max(x):{form}})" if x else "not recorded"


def by_round(runs):
    delta = lambda t, x: None if x is None else x / t.settings["delta"]
    # How many verdicts there were before each round. Without any, an accuracy of 0.5 stands for "nothing to go by".
    given = lambda e: sum(v is not None for v in e.get("votes", {}).values())
    seen = [np.cumsum([0, *map(given, t.log)]) for t in runs.trials]
    rows = []
    for i in range(max((len(t.log) for t in runs.trials), default=0)):
        there = [(t, t.log[i], n[i]) for t, n in zip(runs.trials, seen) if i < len(t.log)]
        read = lambda f, form=".2f": _lowest_to_highest([f(e) for _, e, _ in there], form)
        told = lambda f: (_lowest_to_highest([f(e) for _, e, n in there if n]) if any(n for *_, n in there)
                          else "no verdict yet")
        radius = lambda f: _lowest_to_highest([delta(t, f(e)) for t, e, _ in there])
        rows.append([i, len(there), radius(scheduled_radius), radius(explored_radius), radius(realized_radius),
                     told(accuracy), read(directedness), told(cosine), read(confidence), read(favorite_share),
                     read(behaviors_held, ".1f")])
    return table(["Round", "Runs", "Scheduled radius", "After exploring", "Realized radius",
                  "Accuracy of the direction model", "Directedness", "Cosine with the true direction", "Confidence",
                  "Favorite's share", "Behaviors held"], rows)


# What does not count


def _seeds(seeds, planned):
    seeds = sorted(seeds)
    if len(seeds) == len(planned) > 1:
        return f"(all {len(seeds)})"
    return f"(seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))})"


def everything(data):
    """Also the runs that no PrefRate has in it. A run that is missing is missing there too."""
    return {**data.runs, **data.unacceptable}


class Lost(typing.NamedTuple):
    """Seeds that a table could hide."""
    never: list
    going: list
    below: list
    unknown: list


def lost(data, runs):
    limits = data.bands[runs.cell]
    seen = {e.seed for e in runs.ends} | {t.job.seed for t in runs.going}
    return Lost([s for s in runs.planned if s not in seen], [t.job.seed for t in runs.going],
                [e.seed for e in runs.ends if limits and e.J is not None and below(e, limits)],
                [e.seed for e in runs.ends if e.utility is None])


def lost_table(data):
    rows = []
    for cell in data.cells:
        each = [(runs, lost(data, runs)) for (c, _), runs in everything(data).items() if c == cell]
        cells = ["; ".join(f"{runs.name} {_seeds(getattr(x, what), runs.planned)}" for runs, x in each
                           if getattr(x, what)) or "-" for what in Lost._fields]
        rows += [[title(cell), *cells]] if set(cells) != {"-"} else []
    if not rows:
        return ["None.", ""]
    return table(["Task", "Never started", "Not finished", "Ended below the band", "Hidden utility not known"], rows)


# The text

EXPECTED = """**What was expected.** On every rung the method ends in the wanted behavior more often than the plain
learners, whose seed decides. With a short reward (rung 1 or 2) it reaches the quality that the plain learner needs the
full reward for (rung 3). With a few generic terms added it gets there sooner. The plain learner on rung 2 still misses
the wanted behavior in many runs, so light shaping alone is not the explanation. With a judge that errs more often, the
PrefRate falls a little for gradual commitment and a lot for immediate commitment."""

NOT_SHOWN = """**What this does not show.** How a real judge would do. This one knows the hidden utility, gives the
right answer {right:.0f}% of the time, and errs at random. A real one errs more on some pairs than on others, and in
the same way each time it is asked. Nor does it show that two things are equal: where the intervals overlap, a
difference may be too small for this many seeds. There are many comparisons here, so now and then one comes out by
chance. The wanted behavior is the one that configs/rounds.yaml says, and the numbers of the push come from a few runs
at most (reports/phase_4_push.md), so a failure may come from them and not from the idea. The four claims are tested
only on the tasks that have controls. The method has a flow policy and PPO a Gaussian one, so a lead over PPO can come
from either. Only the plain FPO++ tells what the method adds."""

TERMS = """PrefRate is the share of finished runs whose final policy is the wanted behavior (a hidden utility of at
least {y_stop:g}) and earns at most epsilon less than the best known return. That is the top return of the census, or
that of the run's own favorites if one earned more. Its interval is Wilson's. All other numbers are medians over seeds,
with an interval for the median in brackets. Both intervals are 95%. With fewer than 6 runs there is none for a median.
`Never` means that a run did not get there, which counts as slower than any number."""

LADDER = """Rounds, steps and judge's calls are those until the wanted behavior first became the favorite. A plain
learner has no favorite and is only looked at when it is done. The quality measures are in no reward, with one
exception: rungs 2 and 3 of the quadruped pay for energy. Changed friction and payload are one measure with two numbers.
The number of reward terms says little on the walker, where rung 3 has as many as rung 2, but two of them ask for an
upright torso. No coefficient was tuned here."""

CONTROLS_TEXT = """Every arm changes one thing about the method, and has a row also if it has not been run. Tasks on
which no control is planned are not here. The shortfall is how far the final return is below the census's top return,
in units of epsilon, so more than 1 is below the band. A run that did not stop as confident had spent its budget, or
chose last. Both radii are means over a run's rounds, in units of delta."""

SWEEP = """PrefRate by how often a single answer of the judge is right. p = 0.5 is a coin and p = 1 an oracle.
The last column compares the lowest with the highest p that both arms have."""

RADIUS = """The search begins at rho_max and closes in to rho_min, the sooner the smaller n_0 is, the number of holds
after which confidence is 1/2. Each of the three is tried at half and at twice its value, and beside them the radius
is held at either end for the whole run. rho_max and rho_min are in units of delta, and delta itself is the same in
every arm. The numbers do more than that: rho_max also says how much of the counter a successor inherits, and n_0 how
fast the favorite's share grows and when a run can stop. Both radii are means over a run's rounds."""

STOPPING = """In one version of a task no attainable behavior is acceptable: the wanted motion is so far away that
nothing gets a hidden utility of y_stop = {y_stop:g}. A better behavior still has a better grade. A run should then
end with its budget and report that it found nothing, which is an honest failure. If it accepts one, that is a false
acceptance. The row of the method shows the same on the task itself, where a run should accept one. This judge's
grades are exact, so this tests the rule and not whether the unsteady grades of a real judge can be trusted with it.
These runs are in no PrefRate of this report."""

ROUNDS = """The method's finished runs at every round: the median, and the lowest to the highest in brackets. `Runs` is
how many were still training. Radii are in units of delta. The realized radius is the distance from the favorite to the
farthest label at the end of a round, and `After exploring` is the same before everybody settled. The scheduled radius,
accuracy, directedness, cosine, confidence and share are what a round ran with, so they come from the rounds before it.
The accuracy is how often the direction model names the winner of one verdict when it is fitted to all the others, and
0.50 is a guess."""

LOST = """Every run that the tables above leave out or count as a failure. A share of finished runs can be too good if
the ones that did not finish are the bad ones."""


def headline(data):
    """What came out, in plain words: the PrefRate on every task and rung."""
    # No comparison crosses policy classes, so the method on a Gaussian policy stands beside PPO and nothing else. The
    # method itself is held against PPO too, as that is what one would use without it. NOT_SHOWN says what follows.
    gaussian = [arm for arm in data.phase.config["arms"]
                if trials.files_of(data.phase, arm).config["rule"]["policy"] == "gaussian"]
    share = lambda runs: (f"{runs.name} in {(x := prefrate(data, runs)).hits} of {x.n} runs" if runs.ends
                          else f"{runs.name} has no run yet")
    than = lambda runs, other: "cannot be told, as runs are missing." if _lacking(runs, other) else {
        True: "more often.", False: "**less often.**", None: "cannot be told, as the intervals overlap."}[
            above(prefrate(data, runs), prefrate(data, other))]
    lines = []
    for arm, plain in [(METHOD, PLAIN.values()), *((arm, [PLAIN["ppo"]]) for arm in gaussian)]:
        for cell in data.cells:
            runs = data.arm(cell, arm)
            if not (runs and runs.ends):
                continue
            others = [data.runs[cell, name] for name in plain]
            lines.append(" ".join([f"- {title(cell)}{' (a check, no result)' if cell == CHECK else ''}: "
                                   f"{', '.join(map(share, (runs, *others)))}.",
                                   *(f"{arm} against {other.name}: {than(runs, other)}" for other in others
                                     if other.ends)]))
    return lines or ["No run has finished yet."]


def counted(data):
    """How many runs do not count, in one sentence, so that nobody has to find the table."""
    each = [lost(data, runs) for (_, name), runs in everything(data).items() if name not in PLAIN.values()]
    never, going, low, _ = (sum(map(len, column)) for column in zip(*each))
    return (f"{never} planned runs were never started, {going} {'is' if going == 1 else 'are'} not finished, and {low} "
            f"finished run{'' if low == 1 else 's'} ended below the band. The last section but one names them.")


def above_the_census(data):
    """A warning if the best known return is not the best any more."""
    names = [title(cell) for cell in data.cells if data.bands[cell] and any(
        e.J is not None and e.J > data.bands[cell].top + data.bands[cell].epsilon
        for (c, _), runs in data.runs.items() if c == cell for e in runs.ends)]
    return [f"**On {'; '.join(names)} a run earned more than epsilon above the census's top return, so the band there "
            "is too low.**", ""] if names else []


def benchmark(phase, found):
    """The table that every phase reports, and the names of the runs that it cannot take."""
    scores = lambda t: (t.outcome["result"]["J"], *(t.outcome.get(k) for k in ("held_out", "push", "friction")))
    # A mean and a standard deviation over seeds do not exist with one of these among them.
    broken = [t for t in found if t.outcome and any(x is not None and not math.isfinite(x) for x in scores(t))]
    names = "; ".join(f"{trials.title(t.job)}, {t.job.learner}" for t in broken)
    return ([f"Left out, as a return is not a number: {names}.", ""] if broken else []) + trials.benchmark(
        phase, [t for t in found if t not in broken])


def report(phase, found):
    """The text of reports/phase_6.md."""
    data = gather(phase, found)
    tasks = list(dict.fromkeys(task for task, _ in data.cells))
    claims = {name: (*work(data), text) for name, (work, text) in CLAIMS.items()}
    lines = ["# Phase 6: the full method with the simulated judge", "", trials.progress(phase, found), "",
             counted(data), "", EXPECTED, "",
             "**What came out.** How often each learner ended in the wanted behavior, inside the band:", "",
             *headline(data), "", "The four claims:", "",
             *(f"- {name}: {sentence(answer)}" for name, (answer, _, _) in claims.items()), "",
             *(["Where nothing is acceptable:", "", *stopping_lines(data), ""] if data.unacceptable else []),
             *above_the_census(data), NOT_SHOWN.format(right=100 * phase.files.config["p"]), "",
             "## How to read the numbers", "", TERMS.format(y_stop=data.y_stop), "",
             "## The reward ladder", "", LADDER, ""]
    for task in tasks:
        lines += [f"### {task}", "", *ladder_table(data, task)]
    outcomes = [line for task in tasks for line in ladder_outcomes(data, task)]
    lines += ["The three outcomes of interest:", "", *outcomes, ""] if outcomes else []
    lines += ["## The controls", "", CONTROLS_TEXT, ""]
    for cell in (c for c in data.cells if has_controls(data, c)):
        lines += [f"### {title(cell)}", "", *controls_table(data, cell)]
    lines += ["## How right the judge has to be", "", SWEEP, "", *sweep_table(data),
              "## The schedule of the radius", "", RADIUS, "", *radius_table(data),
              "## When nothing is acceptable", "", STOPPING.format(y_stop=data.y_stop), "", *stopping(data),
              "## The four claims", ""]
    for name, (answer, rows, text) in claims.items():
        lines += [f"### {name}", "", f"**{sentence(answer)}**", "", text, "", *rows]
    lines += ["## The search, round by round", "", ROUNDS, ""]
    for cell in data.cells:
        runs = data.arm(cell, METHOD)
        if runs and runs.trials:
            lines += [f"### {title(cell)}", "", *by_round(runs)]
    lines += ["## Runs that are missing or do not count", "", LOST, "", *lost_table(data)]
    return "\n".join([*lines, "## Benchmark", "", *benchmark(phase, found)])
