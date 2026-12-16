"""The report of the controls: the reward ladder, the controls, and the four claims (Section 7 of the proposal)."""

import collections
import math
import typing

import numpy as np

from src.behavior import measure
from src.experiments import trials
from src.experiments.control_runs import METHOD, PLAIN, gather
from src.experiments.tables import Interval, above, rate, show, show_rate, show_typical, table, title, typical

REWARD_TERMS = {("walker", 1): 1, ("walker", 2): 3, ("walker", 3): 3, ("quadruped", 1): 2, ("quadruped", 2): 5,
                ("quadruped", 3): 14, ("push_t", None): 3, ("xarm_reach", None): 2, ("point_mass", None): 1}
IMMEDIATE = "immediate commitment"
OVERLAP, MISSING = "cannot be told, as the intervals overlap.", "cannot be told, as runs are missing."


def median(runs, name):
    """The median of one number over the finished runs. Runs to which it does not apply have no such entry."""
    return typical([end[name] for end in runs.ends if name in end])


def prefrate(runs):
    """The share of finished runs that end in the wanted behavior, inside the band."""
    if not runs.attainable:
        raise ValueError(f"there is no wanted behavior for {runs.name}, and so no PrefRate")
    told = [end["wanted"] for end in runs.ends if end["wanted"] is not None]
    return rate(sum(told), len(told), len(runs.ends))


def lacking(*groups):
    return any(runs is None or runs.missing for runs in groups)


def named(data, cell):
    """The title of a task and level, which says so if the study's `checks` take that task for a check only."""
    return title(*cell) + (" (a check, no result)" if cell[0] in data.study.config.get("checks", []) else "")


def more_often(a, b):
    """Whether the runs of `a` end in the wanted behavior more often than those of `b`, or None if nobody can tell."""
    return None if lacking(a, b) else above(prefrate(a), prefrate(b))


def show_prefrate(runs):
    x = prefrate(runs)
    if x.n:
        text = [show_rate(x)] + ([f"{x.of - x.n} not known"] if x.n < x.of else [])
    elif x.of:
        text = ["not known" if runs.band else "not known without a reference return"]
    else:
        text = ["no run yet"]
    return ", ".join(text + ([f"{runs.missing} missing"] if runs.missing else []))


def _routes(runs):
    """The commonest route of every final policy."""
    each = [max(end["routes"], key=end["routes"].get) for end in runs.ends if end["routes"]]
    said = ", ".join(f"{route} {n}" for route, n in collections.Counter(each).most_common())
    return said or ("not recorded" if runs.ends else "-")


def _was_favorite(runs):
    """In how many runs the wanted behavior was the favorite after any round."""
    first = [end["first_round"] for end in runs.ends if "first_round" in end]
    if not first:
        return "-"
    told = [i for i in first if i is not None]
    return f"{sum(map(math.isfinite, told))} of {len(told)}" if told else "not recorded"


def verdicts_of(runs):
    return [verdict for end in runs.ends for e in end["log"] for verdict in e["verdicts"]]


def score(verdicts):
    """How often the judge, one answer of it, and the higher return named the better one of two behaviors."""
    told = [v for v in verdicts if v.rival is not None and v.favorite is not None]
    apart = [(v, v.rival > v.favorite) for v in told if v.rival != v.favorite]
    n = len(apart)
    return {"Verdicts": n,
            "Named the better one": rate(sum(v.votes != v.M / 2 and (v.votes > v.M / 2) == better
                                             for v, better in apart), n),
            "Draws": sum(v.votes == v.M / 2 for v, _ in apart),
            "One answer alone": rate(sum(v.votes if better else v.M - v.votes for v, better in apart),
                                     sum(v.M for v, _ in apart)),
            "Return alone": rate(sum(v.earned_more == better for v, better in apart), n),
            "Equally good": len(told) - n}


def show_score(verdicts):
    return {name: show_rate(x) if isinstance(x, Interval) else x for name, x in score(verdicts).items()}


def _median(name, form=".2f"):
    return lambda runs: show_typical(median(runs, name), form)


def _accepted(answer):
    def share(runs):
        return show_rate(rate(sum(end["accepted"] is answer for end in runs.ends), len(runs.ends)))
    return share


def _highest_utility(runs):
    """Of all behaviors that the judge was ever shown in these runs, and of the final ones."""
    return max((end["highest_utility"] for end in runs.ends if end["highest_utility"] is not None), default=None)


COLUMNS = {
    "PrefRate": show_prefrate,
    "Energy per distance (J/m)": _median("energy_per_distance", ".0f"),
    "Recovers from a push": _median("recovery"),
    "Return, changed friction": _median("friction_return", ".1f"),
    "Return, payload": _median("payload_return", ".1f"),
    "Routes": _routes,
    "Closest to the fragile item (m)": _median("clearance"),
    "Solved": _median("solved"),
    "Wanted one was once the favorite": _was_favorite,
    "Rounds until the wanted one": _median("first_round", ".3g"),
    "Million steps until then": _median("first_steps", ".3g"),
    "Judge's calls until then": _median("first_calls", ".3g"),
    "Return shortfall": _median("shortfall"),
    "Judge's calls": _median("calls", ".0f"),
    "Switches": _median("switches", ".0f"),
    "Rounds": _median("rounds", ".0f"),
    "Million steps": _median("steps", ".3g"),
    "Stopped as confident": lambda runs: f"{sum(end['confident'] for end in runs.ends)} of {len(runs.ends)}",
    "Scheduled radius": _median("rho"),
    "Realized radius": _median("realized_radius"),
    "Behaviors held": _median("behaviors"),
    "Vendi score": _median("vendi"),
    "Given up while exploring": _median("given_up"),
    "Directedness": _median("eta"),
    "Cosine with the true direction": _median("cosine"),
    "Stopped without accepting": _accepted(False),
    "Accepted one": _accepted(True),
    "Mean grade at the end": _median("grade"),
    "Highest hidden utility seen": lambda runs: show(_highest_utility(runs)),
    **{name: lambda runs, name=name: show_score(verdicts_of(runs))[name] for name in score([])},
}


def cells(runs, columns):
    return [COLUMNS[name](runs) for name in columns]


def compare(groups, columns):
    """A table with one row for the runs of every arm."""
    return table(["Task", "Arm", *columns], [[title(*runs.cell), runs.name, *cells(runs, columns)] for runs in groups])


LADDER = """Rounds, steps and judge's calls are those until the wanted behavior first became the favorite. A plain
learner has no favorite and is only looked at when it is done. The quality measures are in no reward, with one
exception: levels 2 and 3 of the quadruped pay for energy. Changed friction and payload are one measure with two numbers.
The number of reward terms says little on the walker, where level 3 has as many as level 2, but two of them ask for an
upright torso. No coefficient was tuned here."""

ROBOT = ["Energy per distance (J/m)", "Recovers from a push", "Return, changed friction", "Return, payload"]
SCENE = ["Routes", "Closest to the fragile item (m)", "Solved"]
FIRST = ["Rounds until the wanted one", "Million steps until then", "Judge's calls until then"]
QUALITY = {"energy_per_distance": ("energy per distance", False), "recovery": ("recovery from a push", True),
           "friction_return": ("return on changed friction", True), "payload_return": ("return with a payload", True)}


def ladder_table(data, task):
    columns = ["PrefRate", *(ROBOT if task in measure.ROBOTS else SCENE), "Wanted one was once the favorite", *FIRST]
    rows = [[cell[1] or "standard", runs.name, REWARD_TERMS[cell], *cells(runs, columns)]
            for cell in data.cells if cell[0] == task for runs in data.arms(cell, [*PLAIN.values(), METHOD])]
    return table(["Level", "Learner", "Reward terms", *columns], rows)


def replacement(runs, plain):
    """How the method compares with the plain learner on the full reward, in every measure of quality."""
    said = {True: [], False: [], None: []}
    for name, (words, more_is_better) in QUALITY.items():
        more = above(median(runs, name), median(plain, name))
        said[None if more is None else more == more_is_better].append(words)
    how = {True: "better in", False: "worse in", None: "cannot be told, as the intervals overlap, in"}
    return "; ".join(f"{how[answer]} {', '.join(names)}" for answer, names in said.items() if names) + "."


def ladder_outcomes(data, task):
    """The three outcomes that Section 7.3 names, for a task with levels."""
    method, plain = ({cell[1]: data.arm(cell, name) for cell in data.cells if cell[0] == task}
                     for name in (METHOD, PLAIN["fpopp"]))
    if set(method) != {1, 2, 3}:
        return []
    lines = [f"- Replacement, {task}, reward level {level} against the plain FPO++ on level 3: "
             + (MISSING if lacking(method[level], plain[3]) else replacement(method[level], plain[3])) for level in (1, 2)]
    sooner = missed = MISSING
    if not lacking(method[1], method[2]):
        answer = above(median(method[1], "first_round"), median(method[2], "first_round"))
        sooner = OVERLAP if answer is None else (
            f"the wanted behavior is reached {'sooner' if answer else 'later'} on level 2 than on level 1.")
    found = prefrate(plain[2])
    if found.n and not lacking(plain[2]):
        missed = ("the share of runs in which the plain FPO++ on level 2 missed the wanted behavior is "
                  f"{show_rate(rate(found.n - found.hits, found.n))}.")
    return [*lines, f"- Speed-up from light shaping, {task}: {sooner}", f"- Residual need, {task}: {missed}"]


def ladder(data):
    tasks, lines = dict.fromkeys(task for task, _ in data.cells), ["## The reward ladder", "", LADDER, ""]
    for task in tasks:
        lines += [f"### {task}", "", *ladder_table(data, task)]
    outcomes = [line for task in tasks for line in ladder_outcomes(data, task)]
    return [*lines, *(["The three outcomes of interest:", "", *outcomes, ""] if outcomes else [])]


CONTROLS = """Every arm changes one thing about the method, and has a row also if it has not been run. Tasks on
which no control is planned are not here. The shortfall is how far the final return is below the census's top return,
in units of epsilon, so more than 1 is below the band. A run that did not stop as confident had spent its budget, or
chose last. Both radii are means over a run's rounds, in units of delta."""


def controls(data):
    lines = ["## The controls", "", CONTROLS, ""]
    columns = ["PrefRate", "Return shortfall", "Judge's calls", "Switches", "Million steps", "Stopped as confident",
               "Scheduled radius", "Realized radius"]
    for cell in data.cells:
        arms = data.arms(cell, data.study.config["arms"])
        if any(runs.name != METHOD for runs in arms):
            rows = [[runs.name, *cells(runs, columns)] for runs in arms]
            lines += [f"### {title(*cell)}", "", *table(["Arm", *columns], rows)]
    return lines


def varied(study, name, settings):
    """The arms that the study runs and that differ from this one in nothing but these settings, by their values."""
    ran = {job.learner for job in trials.jobs(study.config)}
    if name not in ran:
        return {}
    rest = {arm: {**trials.flat(trials.files_of(study, arm).config), "judge": about["judge"]}
            for arm, about in study.config["arms"].items() if arm in ran}
    values = {arm: tuple(flat.pop(setting) for setting in settings) for arm, flat in rest.items()}
    return {values[arm]: arm for arm in [*rest, name] if rest[arm] == rest[name]}


ACCURACY = """PrefRate by how often a single answer of the judge is right. p = 0.5 is a coin and p = 1 an oracle.
The last column compares the lowest with the highest p that every arm here has."""


def accuracy(data):
    swept = {name: {p: arm for (p,), arm in varied(data.study, name, ["p"]).items()} for name in (METHOD, IMMEDIATE)}
    every = sorted({p for arms in swept.values() for p in arms}, reverse=True)
    if len(every) < 2:
        return ["This study has the judge at one accuracy only.", ""]
    shared, rows = [p for p in every if all(p in arms for arms in swept.values() if arms)], []
    for cell in data.cells:
        for name, arms in swept.items():
            runs = {p: data.arm(cell, arm) for p, arm in arms.items() if data.arm(cell, arm)}
            ends = [runs[p] for p in shared if p in runs]
            if len(ends) > 1:
                said = {True: "lower", False: "higher", None: "cannot be told"}[more_often(ends[0], ends[-1])]
                rows.append([title(*cell), name, *(show_prefrate(runs[p]) if p in runs else "-" for p in every), said])
    return [ACCURACY, "", *table(["Task", "Arm", *(f"p = {p:g}" for p in every),
                                  f"At p = {min(shared, default=0):g} against {max(shared, default=0):g}"], rows)]


RADIUS = """The search begins at rho_max and closes in to rho_min, the sooner the smaller n_0 is, the number of holds
after which confidence is 1/2. Each of the three is tried at half and at twice its value, and beside them the radius
is held at either end for the whole run. rho_max and rho_min are in units of delta, and delta itself is the same in
every arm. The numbers do more than that: rho_max also says how much of the counter a successor inherits, and n_0 how
fast the favorite's share grows and when a run can stop. Both radii are means over a run's rounds."""


def radius_arms(study):
    """The method, and the arms that differ from it in nothing but the schedule of the radius, with its settings."""
    return varied(study, METHOD, ["rho_max", "rho_min", "n0", "radius"])


def radius(data):
    columns = ["Rounds until the wanted one", "Million steps", "Behaviors held", "Scheduled radius", "Realized radius"]
    numbers, rows = {arm: values[:3] for values, arm in radius_arms(data.study).items()}, []
    for cell in data.cells:
        arms, method = data.arms(cell, numbers), data.arm(cell, METHOD)
        for runs in arms if len(arms) > 1 else []:
            against = {True: "higher", False: "lower", None: "cannot be told"}[more_often(runs, method)]
            rows.append([title(*cell), runs.name, *(f"{x:g}" for x in numbers[runs.name]), show_prefrate(runs),
                         "-" if runs is method else against, *cells(runs, columns)])
    if not rows:
        return ["This study does not sweep the radius.", ""]
    return [RADIUS, "", *table(["Task", "Arm", "rho_max", "rho_min", "n_0", "PrefRate", "PrefRate against the method",
                                *columns], rows)]


STOPPING = """In one version of a task no attainable behavior is acceptable: the wanted motion is so far away that
nothing gets a hidden utility of y_stop = {y_stop:g}. A better behavior still has a better grade. A run should then
end with its budget and report that it found nothing, which is an honest failure. If it accepts one, that is a false
acceptance. The row of the method shows the same on the task itself, where a run should accept one. This judge's
grades are exact, so this tests the rule and not whether the unsteady grades of a real judge can be trusted with it.
These runs are in no PrefRate of this report."""


def stopping_lines(data):
    """Honest failures against false acceptances, for every task that has such a version."""
    accepted = [(runs, sum(end["accepted"] for end in runs.ends)) for runs in data.unattainable]
    return [f"- {title(*runs.cell)}: honest failures {len(runs.ends) - n}, false acceptances {n}, runs that are "
            f"missing {runs.missing}." for runs, n in accepted]


def stopping(data):
    if not data.unattainable:
        return ["This study has no version of a task in which nothing is acceptable.", ""]
    lines = [STOPPING.format(y_stop=data.y_stop), "", *stopping_lines(data), ""]
    for runs in data.unattainable:
        best = _highest_utility(runs)
        if best is not None and best >= data.y_stop:
            lines += [f"**On {title(*runs.cell)} a behavior with a hidden utility of {best:.2f} could be attained "
                      f"after all, and {data.y_stop:g} is acceptable. Its runs do not test the stopping rule.**", ""]
    groups = [runs for version in data.unattainable for runs in (version, *data.arms(version.cell, [METHOD]))]
    return [*lines, *compare(groups, ["Stopped without accepting", "Accepted one", "Mean grade at the end",
                                      "Highest hidden utility seen", "Rounds", "Million steps"])]


class Claim(typing.NamedTuple):
    """`against` are the controls that decide it. `holds` takes the method's runs and theirs, and says True, False or
    None for everything that has to be so. `beside` are more arms for the table with these `columns`."""
    against: list
    holds: typing.Callable
    beside: list
    columns: list
    text: str


SCORES = ["Verdicts", "Named the better one", "Draws", "One answer alone", "Return alone"]


def _repulsion(on, off):
    whole_allowance = Interval(1.0, 1.0, 1.0, 1, 1)
    return [above(median(on, "behaviors"), median(off, "behaviors")), above(whole_allowance, median(on, "given_up"))]


def _selection(method, coin):
    judged, guessed = (score(verdicts_of(runs)) for runs in (method, coin))
    right = judged["Named the better one"]
    return [above(right, guessed["Named the better one"]), above(right, judged["Return alone"])]


def _direction(directed, undirected):
    return [above(median(undirected, "first_round"), median(directed, "first_round"))]


def _commitment(gradual, at_once, last):
    worse = above(prefrate(gradual), prefrate(last)) is False
    return [above(prefrate(gradual), prefrate(at_once)),
            False if worse else above(median(last, "steps"), median(gradual, "steps"))]


CLAIMS = {
    "Repulsion": Claim(
        ["no push"], _repulsion, ["no gate"],
        ["Behaviors held", "Vendi score", "Given up while exploring", "Return shortfall"],
        """With the push, the labels hold more distinct behaviors inside the tie band than without
it, and challengers pay less for that than the allowance beta (K - 1). It holds if both are so. `Behaviors held` is the
mean over a run's rounds. `Given up while exploring` is how far challengers were below the best return of any favorite
when exploring ended, as a share of the allowance, so 1 is all that they may pay. Without the push it shows what they
lack for other reasons, since a label that has not learned the task yet earns less too. `no gate` has the push and
nothing that guards the return."""),
    "Selection": Claim(
        ["coin"], _selection, ["oracle"], [*SCORES, "Equally good", "PrefRate"],
        """The judge names the behavior that is better on what the reward never measured. It holds
if more of its verdicts are right than those of a coin, and more than if the higher return had been taken on the same
pairs. `One answer alone` is how often a single answer is right, which is the same with M = 1 in place of M = 4. A draw
names nobody and keeps the favorite, so it is not counted as right. Pairs that are equally good have no better one and
are only counted. The intervals take verdicts as independent, although those of one run are not quite."""),
    "Direction": Claim(
        ["undirected"], _direction, ["no scout", "random direction"],
        [*FIRST, "Directedness", "Cosine with the true direction"],
        """Past verdicts lead challengers to the wanted behavior in fewer rounds than an undirected
ring does. It holds if that is so against `undirected`. `no scout` and `random direction` show which part did it. A run
that never got there counts as slower than all others."""),
    "Commitment": Claim(
        [IMMEDIATE, "choose last"], _commitment, [],
        ["PrefRate", "Million steps", "Judge's calls", "Switches", "Behaviors held"],
        """One policy ends in the chosen behavior, cheaply, although the judge errs. It holds if
the PrefRate is above that of committing at the first verdict, and if it takes fewer simulator steps than choosing last
without a lower PrefRate. The steps are those of the whole run. The section on the judge's accuracy has the same for a
judge that errs more."""),
}


def finding(data, cell, claim):
    """Whether a claim holds on one task and level, and if that is None, why it cannot be told."""
    names = [METHOD, *claim.against]
    groups = [data.arm(cell, name) for name in names]
    absent = [f"`{name}`" for name, runs in zip(names, groups) if runs is None]
    if absent:
        return None, f"{' and '.join(absent)} {'is' if len(absent) == 1 else 'are'} not planned there"
    if lacking(*groups):
        return None, "runs are missing"
    parts = claim.holds(*groups)
    if False in parts:
        return False, ""
    return (True, "") if all(parts) else (None, "the intervals overlap")


def tested(data, claim):
    """The tasks and levels that have one of a claim's controls."""
    return [cell for cell in data.cells if data.arms(cell, claim.against)]


def sentence(data, claim):
    """Whether a claim holds, on every task and level that has one of its controls."""
    where = {}
    for cell in tested(data, claim):
        where.setdefault(finding(data, cell, claim), []).append(named(data, cell))
    words = {True: "held", False: "did not hold", None: "cannot be told"}
    said = [f"On {'; '.join(names)} it {words[held]}{f' ({why})' if why else ''}."
            for (held, why), names in where.items()]
    return " ".join(said) or "It cannot be told, as no control for it is planned."


def claim_table(data, claim):
    """The arms of a claim below each other, on every task that has two of them."""
    rows = []
    for cell in data.cells:
        arms = data.arms(cell, [METHOD, *claim.against, *claim.beside])
        rows += arms if len(arms) > 1 else []
    return compare(rows, claim.columns)


DISTANCES = {"1 to 2 delta": (1, 2), "2 to 4 delta": (2, 4), "4 delta or more": (4, math.inf)}


def verdicts_by_distance(data):
    every, rows = [v for cell in data.cells for runs in data.arms(cell, [METHOD]) for v in verdicts_of(runs)], []
    for name, (low, high) in DISTANCES.items():
        found = show_score([v for v in every if v.distance is not None and low <= v.distance < high])
        rows.append([name, *(found[column] for column in SCORES)])
    return ["The same verdicts of the method on all tasks together, by the distance between the two behaviors. This "
            "cannot show that the judge is more reliable on pairs that are far apart, as the simulated one is wrong "
            "equally often at every distance. It shows which pairs the search made.", "",
            *table(["Distance", *SCORES], rows)]


def claims(data):
    lines = []
    for name, claim in CLAIMS.items():
        lines += [f"### {name}", "", f"**{sentence(data, claim)}**", ""]
        if tested(data, claim):
            lines += [claim.text, "", *claim_table(data, claim)]
            lines += verdicts_by_distance(data) if name == "Selection" else []
    return lines


SEARCH = """The method's finished runs at every round: the median, and the lowest to the highest in brackets. `Runs` is
how many were still training. Radii are in units of delta. The realized radius is the distance from the favorite to the
farthest label at the end of a round, and `After exploring` is the same before everybody settled. The scheduled radius,
accuracy, directedness, cosine, confidence and share are what a round ran with, so they come from the rounds before it.
The accuracy is how often the direction model names the winner of one verdict when it is fitted to all the others, and
0.50 is a guess."""

BY_ROUND = {"Scheduled radius": "rho", "After exploring": "explored", "Realized radius": "realized_radius",
            "Accuracy of the direction model": "accuracy", "Directedness": "eta",
            "Cosine with the true direction": "cosine", "Confidence": "c", "Favorite's share": "share",
            "Behaviors held": "behaviors"}


def _low_to_high(values, form):
    """For a few runs at one round, where an interval would say nothing."""
    x = [v for v in values if v is not None]
    return f"{np.median(x):{form}} ({min(x):{form}} to {max(x):{form}})" if x else "not recorded"


def by_round(runs):
    rows, logs = [], [end["log"] for end in runs.ends]
    for i in range(max(map(len, logs), default=0)):
        there = [log for log in logs if i < len(log)]
        judged = [log for log in there if any(e["verdicts"] for e in log[:i])]
        shown = {name: _low_to_high([log[i][name] for log in there], ".1f" if name == "behaviors" else ".2f")
                 for name in BY_ROUND.values()}
        for name in ("accuracy", "cosine"):
            shown[name] = _low_to_high([log[i][name] for log in judged], ".2f") if judged else "no verdict yet"
        rows.append([i, len(there), *shown.values()])
    return table(["Round", "Runs", *BY_ROUND], rows)


def search(data):
    lines = ["## The search, round by round", "", SEARCH, ""]
    for cell in data.cells:
        for runs in data.arms(cell, [METHOD]):
            lines += [f"### {title(*cell)}", "", *by_round(runs)] if runs.ends else []
    return lines


LOST = """Every run that the tables above leave out or count as a failure. A share of finished runs can be too good if
the ones that did not finish are the bad ones."""


def lost(runs):
    """Seeds that a table could hide, by the column that names them."""
    seen = {*runs.going, *(end["seed"] for end in runs.ends)}
    return {"Never started": [seed for seed in runs.planned if seed not in seen], "Not finished": runs.going,
            "Ended below the band": [end["seed"] for end in runs.ends if end["below"]],
            "Hidden utility not known": [end["seed"] for end in runs.ends if end["utility"] is None]}


def _seeds(seeds, planned):
    if len(seeds) == len(planned) > 1:
        return f"(all {len(seeds)})"
    return f"(seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, sorted(seeds)))})"


def lost_table(data):
    rows, columns = [], ["Never started", "Not finished", "Ended below the band", "Hidden utility not known"]
    for cell in data.cells:
        each = [(runs, lost(runs)) for runs in data.runs.values() if runs.cell == cell]
        named = ["; ".join(f"{runs.name} {_seeds(seeds[column], runs.planned)}" for runs, seeds in each
                           if seeds[column]) or "-" for column in columns]
        rows += [[title(*cell), *named]] if set(named) != {"-"} else []
    return table(["Task", *columns], rows) if rows else ["None.", ""]


def headline(data):
    """What came out, in plain words: the PrefRate on every task and level."""
    ppo, fpopp = PLAIN.values()
    pairs = [(METHOD, [ppo, fpopp])]
    pairs += [(arm, [ppo]) for arm in data.study.config["arms"]
              if trials.files_of(data.study, arm).config["rule"]["policy"] == "gaussian"]

    def share(runs):
        if not runs.ends:
            return f"{runs.name} has no run yet"
        x = prefrate(runs)
        return f"{runs.name} in {x.hits} of {x.n} runs"

    def against(runs, other):
        said = {True: "more often.", False: "**less often.**", None: OVERLAP}[more_often(runs, other)]
        return f" {runs.name} against {other.name}: {MISSING if lacking(runs, other) else said}"

    lines = []
    for arm, learners in pairs:
        for cell in data.cells:
            runs, others = data.arm(cell, arm), data.arms(cell, learners)
            if runs and runs.ends:
                lines.append(f"- {named(data, cell)}: {', '.join(map(share, (runs, *others)))}."
                             + "".join(against(runs, other) for other in others if other.ends))
    return lines or ["No run has finished yet."]


def above_the_census(data):
    """A warning if the best known return is not the best any more."""
    over = [runs.cell for runs in data.runs.values() if runs.attainable and runs.band
            and any(end["J"] is not None and end["J"] > runs.band.top + runs.band.epsilon for end in runs.ends)]
    names = "; ".join(title(*cell) for cell in dict.fromkeys(over))
    return [f"**On {names} a run earned more than epsilon above the census's top return, so the band there is too "
            "low.**", ""] if names else []


EXPECTED = """**What was expected.** On every level the method ends in the wanted behavior more often than the plain
learners, whose seed decides."""

EXPECTED_LADDER = """With a short reward (level 1 or 2) it reaches the quality that the plain learner needs the full
reward for (level 3). With a few generic terms added it gets there sooner. The plain learner on level 2 still misses the
wanted behavior in many runs, so light shaping alone is not the explanation."""

EXPECTED_ACCURACY = """With a judge that errs more often, the PrefRate falls a little for gradual commitment and a lot
for immediate commitment."""

NOT_SHOWN = """**What this does not show.** How a real judge would do. This one knows the hidden utility, gives the
right answer {right:.0f}% of the time, and errs at random. A real one errs more on some pairs than on others, and in
the same way each time it is asked. Nor does it show that two things are equal: where the intervals overlap, a
difference may be too small for this many seeds. There are many comparisons here, so now and then one comes out by
chance. The wanted behavior is the one that configs/{rounds} says, and the numbers of the push there come from a
sweep of a few runs at most, so a failure may come from them and not from the idea. The four claims are tested
only on the tasks that have controls. The method has a flow policy and PPO a Gaussian one, so a lead over PPO can come
from either. Only the plain FPO++ tells what the method adds."""

TERMS = """PrefRate is the share of finished runs whose final policy is the wanted behavior (a hidden utility of at
least {y_stop:g}) and earns at most epsilon less than the best known return. That is the top return of the census, or
that of the run's own favorites if one earned more. Its interval is Wilson's. All other numbers are medians over seeds,
with an interval for the median in brackets. Both intervals are 95%. With fewer than 6 runs there is none for a median.
`Never` means that a run did not get there, which counts as slower than any number."""


def summary(data, found):
    below = [end for runs in data.runs.values() if runs.name not in PLAIN.values() for end in runs.ends if end["below"]]
    expected = [EXPECTED, *([EXPECTED_LADDER] if any(ladder_outcomes(data, task) for task, _ in data.cells) else []),
                *([EXPECTED_ACCURACY] if len(varied(data.study, IMMEDIATE, ["p"])) > 1 else [])]
    return ["# The full method with the simulated judge, and its controls", "", trials.progress(data.study, found), "",
            f"Finished runs that ended below the band: {len(below)}. The last section but one names every run that "
            "does not count.", "", "\n".join(expected), "",
            "**What came out.** How often each learner ended in the wanted behavior, inside the band:", "",
            *headline(data), "", "The four claims:", "",
            *(f"- {name}: {sentence(data, claim)}" for name, claim in CLAIMS.items()), "",
            *(["Where nothing is acceptable:", "", *stopping_lines(data), ""] if data.unattainable else []),
            *above_the_census(data),
            NOT_SHOWN.format(right=100 * data.study.files.config["p"], rounds=data.study.config["rounds"]), "",
            "## How to read the numbers", "", TERMS.format(y_stop=data.y_stop), ""]


def benchmark(study, found):
    """The table that every study reports, and the names of the runs that it cannot take."""
    broken = [t for t in found if t.outcome and any(
        x is not None and not math.isfinite(x)
        for x in (t.outcome["result"]["J"], *(t.outcome.get(name) for name in ("held_out", "push", "friction"))))]
    names = "; ".join(trials.run_name(t.job) for t in broken)
    return ([f"Left out, as a return is not a number: {names}.", ""] if broken else []) + trials.benchmark(
        study, [t for t in found if t not in broken])


def report(study, found):
    data = gather(study, found)
    return "\n".join([
        *summary(data, found), *ladder(data), *controls(data),
        "## How right the judge has to be", "", *accuracy(data),
        "## The schedule of the radius", "", *radius(data),
        "## When nothing is acceptable", "", *stopping(data),
        "## The four claims", "", *claims(data), *search(data),
        "## Runs that are missing or do not count", "", LOST, "", *lost_table(data),
        "## Benchmark", "", *benchmark(study, found)])
