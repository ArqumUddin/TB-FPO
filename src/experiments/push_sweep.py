"""The sweep that sets the push: what every setting did, and which one the rule chooses."""

import math
import typing

import numpy as np

from src.experiments import trials
from src.experiments.tables import mean, show, table, title, typical
from src.method import gate

FAMILIES = {"push": "The push", "noise": "The noise schedule, a control"}

EXPECTED = """**What was expected.** With the present values no challenger leaves the favorite's place, as on the
toys. With a stronger push or longer exploring some do, and after settling they are back within epsilon of the best
return, as another behavior. The favorite stays where it is. If no setting does that, the push itself is at fault and
not its numbers."""

NOT_SWEPT = """**What was not swept.** delta and epsilon, which the census fixed before any policy was compared.
rho_min and n_0, which matter once the search closes in, and that takes a judge. Only the full plan sweeps them, in
configs/controls.yaml. The bandwidth, which is half the radius, and the window of a gait. I_final and the simulation
budget, as nothing is pushed in the closing stage. K, the shares, recycling and all settings of the learner. Other
combinations, other tasks and levels, and a setting on a task whose table below has no row for it."""

NO_REWARD = """All of these are numbers of the method, and no reward is touched (rule 5 of AGENT_INSTRUCTIONS.md). The
push is paid by the trainer, outside of the task, and every return here is the task's alone."""

NOT_SHOWN = """**What this does not show.** Whether any of the behaviors is a good one, as nobody was asked. Nor that
the push is worth having, which is what configs/push.yaml is for. Labels can also end up apart by chance, and the row
`no push` shows how often they do. The best of many settings on {seeds} seeds each looks better than it is, so the one
that is chosen is tried again there, on other seeds."""

TERMS = """Only the last {counted:.0f}% of a run's rounds count, as the labels still learn the task before that. All
seeds of a setting are taken together.

- `Away when exploring ended`: how many challengers were at least delta from the favorite then, of all whose place is
  known. `How far` is the median over all of them and the farthest, in units of delta.
- `Back in the band`: how many of those that were away ended the round within epsilon of the best return, with a
  single behavior that is still at least delta from the favorite's.
- `Rounds with one`: the rounds in which at least one challenger did both. The rule goes by these.
- `Behaviors held` and `Vendi score` are means over the rounds, and count what every report counts.
- `Given up while exploring`: how far challengers were below the best return of any favorite when exploring ended, as
  a median, in epsilon and as a share of the allowance e_max. Without the push it is what they lack for other reasons.
- `The favorite left its place`: the rounds that it ended at least delta from where it was one round before."""

RULE = """This rule was fixed in configs/push_sweep.yaml before any run. It is the same for every task, and it knows
neither a judge nor the hidden utility. A setting passes if two things are so on every task:

1. In at least {found:.0f}% of the rounds a challenger was away when exploring ended and back in the band at the end.
2. The favorite left its place in at most {dragged:.0f} percentage points more of the rounds than without the push.

Of those that pass, the one whose labels hold the most behaviors is taken, by its worst task. Up to {equal:g} fewer
count as as many, and then the one that gave up the least return while exploring is taken, in units of epsilon. Only a
setting that was run on every task can be taken, as one has to do for all of them."""


class Rule(typing.NamedTuple):
    """`choice` in the config. docs/DECISIONS.md says what each number is for."""
    left_out: float
    found: float
    dragged: float
    equal: float


def rule(study):
    """The numbers of the rule. Raises if one is misspelled or missing, or if a task has no runs without the push."""
    given = study.config.get("choice", {})
    if wrong := given.keys() ^ set(Rule._fields):
        raise ValueError(f"the choice of {study.name} has to have {', '.join(Rule._fields)}. Wrong: {', '.join(wrong)}")
    if wrong := [name for name in ("left_out", "found", "dragged") if not 0 <= given[name] < 1]:
        raise ValueError(f"{', '.join(wrong)} in the choice of {study.name} has to be a share, from 0 to 1")
    for cell in planned(study):
        if not reference(study, cell):
            raise ValueError(f"{title(*cell)} has no runs without the push to compare with")
    return Rule(**given)


def planned(study):
    """The settings of every task and level, in the order of the config."""
    found = {}
    for job in trials.jobs(study.config):
        found.setdefault(job[:2], set()).add(job.learner)
    return {cell: [arm for arm in study.config["arms"] if arm in arms] for cell, arms in found.items()}


def family(study, arm):
    """Which number a setting is there for: one of the push or that of the noise schedule. None without the push."""
    rule = trials.files_of(study, arm).config["rule"]
    if not rule["push"]:
        return None
    return "noise" if rule["noise"] == "scheduled" else "push"


def reference(study, cell):
    """The arm without the push that a task's settings are compared with."""
    return next((arm for arm in planned(study)[cell] if family(study, arm) is None), None)


class Row(typing.NamedTuple):
    """One setting on one task and level. Distances are in delta, `price` in epsilon, `given_up` in allowances."""
    lacking: list
    runs: int
    rounds: int
    placed: int
    away: int
    back: int
    runs_away: int
    found: int
    distance: float | None
    farthest: float | None
    behaviors: float | None
    vendi: float | None
    given_up: float | None
    price: float | None
    left: int
    followed: int


def _challengers(entry, delta):
    """(distance from the favorite when exploring ended, whether it came back), for all that had a place then."""
    favorite, landed = entry["favorite"], entry["landed"]
    distance = gate.gaps(np.array(landed["z"]), np.array(landed["spread"]), favorite) / delta
    return [(float(D), bool(D >= 1 and k in entry["held"] and delta <= entry["D"][k] < math.inf))
            for k, D in enumerate(distance) if k != favorite and math.isfinite(D)]


def _row(jobs, found, left_out):
    done = [t for t in found if t.outcome and t.log]
    s, logs = done[0].settings if done else None, [t.log[math.ceil(left_out * len(t.log)):] for t in done]
    entries = [e for log in logs for e in log]
    each = [[_challengers(e, s["delta"]) for e in log] for log in logs]
    placed = [challenger for run in each for a_round in run for challenger in a_round]
    distances = [D for D, _ in placed]
    drags = [trials.drag(t, len(t.log) - len(log)) for t, log in zip(done, logs)]
    given_up = trials.given_up(entries, s)
    return Row(
        lacking=[job for job in jobs if job not in {t.job for t in done}], runs=len(done), rounds=len(entries),
        placed=len(placed), away=sum(D >= 1 for D in distances), back=sum(back for _, back in placed),
        runs_away=sum(any(D >= 1 for a_round in run for D, _ in a_round) for run in each),
        found=sum(any(back for _, back in a_round) for run in each for a_round in run),
        distance=typical(distances).middle, farthest=max(distances, default=None),
        behaviors=mean(e["behaviors"] for e in entries), vendi=mean(e["vendi"] for e in entries), given_up=given_up,
        price=None if given_up is None else given_up * trials.allowance(entries[0], s) / s["epsilon"],
        left=sum(d.left for d in drags), followed=sum(d.rounds for d in drags))


def rows(study, found):
    """A row for every planned setting, by task and level and arm."""
    left_out, jobs, by_job = rule(study).left_out, {}, {t.job: t for t in found}
    for job in trials.jobs(study.config):
        jobs.setdefault((job[:2], job.learner), []).append(job)
    return {key: _row(mine, [by_job[job] for job in mine if job in by_job], left_out) for key, mine in jobs.items()}


def _at_most(a, b):
    return round(a - b, 9) <= 0


def passes(row, without, limits):
    """Whether a setting passes on one task, or None if a missing run could decide that. `without` has no push."""
    if row.lacking:
        return None
    if not row.rounds or not _at_most(limits.found, row.found / row.rounds):
        return False
    if without.lacking:
        return None
    share = lambda r, unknown: r.left / r.followed if r.followed else unknown
    return _at_most(share(row, 1.0) - share(without, 0.0), limits.dragged)


class Choice(typing.NamedTuple):
    name: str | None
    text: str


def _numbers(study, arm):
    """The numbers of a setting that are not the present ones, named as in rounds.yaml."""
    mine, present = trials.flat(trials.files_of(study, arm).config), trials.flat(study.files.config)
    return {name: value for name, value in mine.items() if value != present[name] and name not in ("push", "noise")}


def _best(arms, results, cells, limits):
    held = {arm: min(results[cell, arm].behaviors for cell in cells) for arm in arms}
    as_many = [arm for arm in arms if _at_most(max(held.values()) - held[arm], limits.equal)]
    price = lambda row: math.inf if row.price is None else round(row.price, 9)
    return min(as_many, key=lambda arm: max(price(results[cell, arm]) for cell in cells))


def choose(study, results, kind):
    """Applies the rule to what `rows` gives, for the settings of one of the FAMILIES."""
    limits, answers = rule(study), {}
    for cell, arms in planned(study).items():
        without = results[cell, reference(study, cell)]
        for arm in arms:
            if family(study, arm) == kind:
                answers.setdefault(arm, {})[cell] = passes(results[cell, arm], without, limits)
    if not answers:
        return Choice(None, "Not swept in this study.")
    cells = [cell for cell in planned(study) if any(cell in by_cell for by_cell in answers.values())]
    everywhere = {arm: list(by_cell.values()) for arm, by_cell in answers.items() if by_cell.keys() == set(cells)}
    passed = [arm for arm, said in everywhere.items() if all(said)]
    undecided = [arm for arm, said in everywhere.items() if None in said and False not in said]
    best = _best(passed, results, cells, limits) if passed else None

    elsewhere = [f"`{arm}`" for arm, by_cell in answers.items() if arm not in everywhere and all(by_cell.values())]
    aside = (f" Not every task has {' and '.join(elsewhere)}, which passed where it was run. It cannot be taken before "
             "it was run on all of them." if elsewhere else "")
    if undecided:
        lacking = list(dict.fromkeys(job for arm in undecided for cell in cells
                                     for name in (arm, reference(study, cell)) for job in results[cell, name].lacking))
        more = f" and {len(lacking) - 5} more" if len(lacking) > 5 else ""
        so_far = f"So far it would be `{best}`." if best else "So far no setting passes that has all of its runs."
        return Choice(None, "**Not settled yet.** Runs are missing that could change the choice: "
                            f"{'; '.join(map(trials.run_name, lacking[:5]))}{more}. {so_far}{aside}")
    if not best:
        return Choice(None, "**No setting passes.** None is taken, and the present values stay what they are, "
                            f"which is guesses. The limits are not moved to let one pass.{aside}")
    numbers = ", ".join(f"{name}: {value:g}" for name, value in _numbers(study, best).items())
    where = f"configs/{study.config['rounds']}"
    put = f"{where} gets {numbers}." if numbers else f"The present values stay in {where}."
    others = ", ".join(f"`{arm}`" for arm in passed if arm != best)
    beaten = f" Also passed: {others}." if others else " No other setting passed."
    return Choice(best, f"**`{best}` is taken.** {put}{beaten}{aside}")


def settings_table(study, results, cell):
    limits, without, lines = rule(study), results[cell, reference(study, cell)], []
    for arm in planned(study)[cell]:
        row = results[cell, arm]
        n = len(row.lacking)
        lost = f"{n} run{'s' if n > 1 else ''} missing" if n else ""
        if family(study, arm) is None:
            said = f"-, {lost}" if lost else "-"
        else:
            said = {True: "**yes**", False: "no", None: f"not known, {lost or 'as `no push` is not finished'}"}[
                passes(row, without, limits)]
        far = "-" if row.distance is None else f"{show(row.distance)}, at most {show(row.farthest)}"
        paid = "-" if row.given_up is None else f"{show(row.price, '.1f')} epsilon ({100 * row.given_up:.0f}%)"
        lines.append([arm, f"{row.away} of {row.placed}", far, f"{row.runs_away} of {row.runs}",
                      f"{row.back} of {row.away}", f"{row.found} of {row.rounds}", show(row.behaviors),
                      show(row.vendi), paid, f"{row.left} of {row.followed}", said])
    return table(["Setting", "Away when exploring ended", "How far", "Runs in which one was", "Back in the band",
                  "Rounds with one", "Behaviors held", "Vendi score", "Given up while exploring",
                  "The favorite left its place", "Passes"], lines)


def _whether_anybody_left(study, results):
    """The worry that the sweep began with, answered for the setting that changes nothing."""
    present = next(arm for arm in study.config["arms"] if family(study, arm) == "push" and not _numbers(study, arm))
    where = " and ".join(f"in {row.runs_away} of {row.runs} runs on {title(*cell)}"
                         for (cell, arm), row in results.items() if arm == present and row.runs)
    return (f"With the present values a challenger was away from the favorite when exploring ended {where}." if where
            else "No run with the present values has finished yet.")


def report(study, found):
    limits, results = rule(study), rows(study, found)
    choices = {kind: choose(study, results, kind).text for kind in FAMILIES}
    seeds = max(row.runs + len(row.lacking) for row in results.values())
    lines = ["# Setting the push", "", trials.progress(study, found), "", EXPECTED, "",
             f"**What came out.** {_whether_anybody_left(study, results)} {choices['push']}", "",
             NO_REWARD, "", NOT_SWEPT, "", NOT_SHOWN.format(seeds=seeds), "",
             "## What every setting did", "", TERMS.format(counted=100 * (1 - limits.left_out)), ""]
    for cell in planned(study):
        lines += [f"### {title(*cell)}", "", *settings_table(study, results, cell)]
    lines += ["## Benchmark", "", *trials.benchmark(study, found), "## The choice", "",
              RULE.format(found=100 * limits.found, dragged=100 * limits.dragged, equal=limits.equal), ""]
    for kind, words in FAMILIES.items():
        lines += [f"{words}: {choices[kind]}", ""]
    return "\n".join(lines)
