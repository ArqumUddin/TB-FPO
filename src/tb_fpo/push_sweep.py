"""The sweep that sets the push (Phase 4): what every setting did, and which one the rule chooses.

The rule stands under `choice` in configs/phase_4_push.yaml and was written down before any run. It goes by returns and
places alone. These runs have no judge, and the hidden utility is not measured in them.
"""

import math
import typing

import numpy as np

from tb_fpo import gate, ladder, trials
from tb_fpo.trials import show

FAMILIES = {"push": "The push", "noise": "The noise schedule, a control of Phase 6"}

EXPECTED = """**What was expected.** With the present values no challenger leaves the favorite's place, as on the
toys. With a stronger push or longer exploring some do, and after settling they are back within epsilon of the best
return, as another behavior. The favorite stays where it is. If no setting does that, the push itself is at fault and
not its numbers."""

NOT_SWEPT = """**What was not swept.** delta and epsilon, which the census fixed before any policy was compared.
rho_min and n_0, which matter once the search closes in, and that takes a judge: Phase 6 sweeps them. The bandwidth,
which is half the radius, and the window of a gait. I_final and the simulation budget, as nothing is pushed in the
closing stage. K, the shares, recycling and all settings of the learner. Combinations other than the two pairs, the
other tasks and rungs, and noise_max on the walker."""

NO_REWARD = """All of these are numbers of the method, and no reward is touched (rule 5 of AGENT_INSTRUCTIONS.md). The
push is paid by the trainer, outside of the task, and every return here is the task's alone."""

NOT_SHOWN = """**What this does not show.** Whether any of the behaviors is a good one, as nobody was asked. Nor that
the push is worth having, which is what the second part of Phase 4 is for. Labels can also end up apart by chance, and
the row `no push` shows how often they do. The best of many settings on {seeds} seeds each looks better than it is, so
the one that is chosen is tried again in Phase 4, on other seeds."""

TERMS = """Only the last {counted:.0f}% of a run's rounds count, as the labels still learn the task before that. All
seeds of a setting are taken together.

- `Away when exploring ended`: how many challengers were at least delta from the favorite then, of all whose place is
  known. `How far` is the median over all of them and the farthest, in units of delta.
- `Back in the band`: how many of those that were away ended the round within epsilon of the best return, with a
  single behavior that is still at least delta from the favorite's.
- `Rounds with one`: the rounds in which at least one challenger did both. The rule goes by these.
- `Behaviors held` and `Vendi score` are means over the rounds, and count what Phase 4 counts.
- `Given up while exploring`: how far challengers were below the best return of any favorite when exploring ended, as
  a median, in epsilon and as a share of the allowance e_max. Without the push it is what they lack for other reasons.
- `The favorite left its place`: the rounds that it ended at least delta from where it was one round before."""

RULE = """This rule was fixed in configs/phase_4_push.yaml before any run. It is the same for every task, and it knows
neither a judge nor the hidden utility. A setting passes if two things are so on every task:

1. In at least {found:.0f}% of the rounds a challenger was away when exploring ended and back in the band at the end.
2. The favorite left its place in at most {dragged:.0f} percentage points more of the rounds than without the push.

Of those that pass, the one whose labels hold the most behaviors is taken, by its worst task. Up to {equal:g} fewer
count as as many, and then the one that gave up the least return while exploring is taken, in units of epsilon. Only a
setting that was run on every task can be taken, as one has to do for all of them."""


class Rule(typing.NamedTuple):
    """`choice` in the config, which says what each number is for."""
    left_out: float
    found: float
    dragged: float
    equal: float


def rule(phase):
    """The numbers of the rule. Raises if one is misspelled or missing, or if a task has no runs without the push."""
    given = phase.config.get("choice", {})
    if wrong := given.keys() ^ set(Rule._fields):
        raise ValueError(f"the choice of {phase.name} has to have {', '.join(Rule._fields)}. Wrong: {', '.join(wrong)}")
    if wrong := [name for name in ("left_out", "found", "dragged") if not 0 <= given[name] < 1]:
        raise ValueError(f"{', '.join(wrong)} in the choice of {phase.name} has to be a share, from 0 to 1")
    for cell, arms in planned(phase).items():
        if not any(family(phase, arm) is None for arm in arms):
            raise ValueError(f"{title(cell)} has no runs without the push to compare with")
    return Rule(**given)


def title(cell):
    return ladder.title(cell)


def planned(phase):
    """The settings of every task and rung, in the order of the config."""
    found = {}
    for job in trials.jobs(phase.config):
        found.setdefault(job[:2], set()).add(job.learner)
    return {cell: [arm for arm in phase.config["arms"] if arm in arms] for cell, arms in found.items()}


def family(phase, arm):
    """Which number a setting is there for: one of the push or that of the noise schedule. None without the push."""
    rule = trials.files_of(phase, arm).config["rule"]
    return None if not rule["push"] else "noise" if rule["noise"] == "scheduled" else "push"


# What the runs did


class Row(typing.NamedTuple):
    """One setting on one task and rung, over the rounds that count. All but `lacking` is about finished runs."""
    lacking: tuple  # jobs without an end
    runs: int
    rounds: int
    placed: int  # challengers whose place was known when exploring ended, one per round and label
    away: int  # those at least delta from the favorite
    back: int  # and those of them that tied at the end of the round, as another behavior
    runs_away: int  # runs in which one was ever away
    found: int  # rounds with at least one that was away and came back
    distance: float | None  # the median, in units of delta
    farthest: float | None
    behaviors: float | None
    vendi: float | None
    given_up: float | None  # as a share of the allowance
    price: float | None  # the same in units of epsilon
    left: int  # rounds in which the favorite left its place
    followed: int  # of so many for which that is known

    @property
    def missing(self):
        return len(self.lacking)


def _challengers(entry, delta):
    """(distance from the favorite when exploring ended, whether it came back), for all that had a place then."""
    favorite, landed = entry["favorite"], entry["landed"]
    distance = gate.gaps(np.array(landed["z"]), np.array(landed["spread"]), favorite) / delta
    for k, D in enumerate(distance):
        if k != favorite and math.isfinite(D):
            # `held` is the method's own list of labels that have one behavior and earn as much as the best.
            yield float(D), bool(D >= 1 and k in entry["held"] and delta <= entry["D"][k] < math.inf)


def _row(jobs, found, left_out):
    done = [t for t in found if t.outcome and t.log]
    lacking = tuple(job for job in jobs if job not in {t.job for t in done})
    if not done:
        return Row(lacking, 0, 0, 0, 0, 0, 0, 0, *[None] * 6, 0, 0)
    skip = [math.ceil(left_out * len(t.log)) for t in done]
    logs = [t.log[n:] for t, n in zip(done, skip)]
    s, entries = done[0].settings, [e for log in logs for e in log]
    each = [[list(_challengers(e, s["delta"])) for e in log] for log in logs]  # per run and round
    placed = [c for run in each for a_round in run for c in a_round]
    drags = [trials.drag(t, n) for t, n in zip(done, skip)]
    given_up = ladder.given_up(done[0]._replace(log=entries))
    return Row(
        lacking, len(done), len(entries), len(placed), sum(D >= 1 for D, _ in placed), sum(back for _, back in placed),
        sum(any(D >= 1 for a_round in run for D, _ in a_round) for run in each),
        sum(any(back for _, back in a_round) for run in each for a_round in run),
        float(np.median([D for D, _ in placed])) if placed else None, max((D for D, _ in placed), default=None),
        float(np.mean([e["behaviors"] for e in entries])), float(np.mean([e["vendi"] for e in entries])), given_up,
        # Without a judge the search stays wide open, so every round has the same allowance.
        None if given_up is None else given_up * ladder.allowance(entries[0], s) / s["epsilon"],
        sum(d.left for d in drags), sum(d.rounds for d in drags))


def rows(phase, found):
    """A row for every planned setting, by task and rung and arm."""
    left_out, jobs, by_job = rule(phase).left_out, {}, {t.job: t for t in found}
    for job in trials.jobs(phase.config):
        jobs.setdefault((job[:2], job.learner), []).append(job)
    return {key: _row(mine, [by_job[job] for job in mine if job in by_job], left_out) for key, mine in jobs.items()}


# The choice


def _at_most(a, b):
    return round(a - b, 9) <= 0  # 0.4 - 0.3 is more than 0.1 on a computer


def passes(row, without, limits):
    """Whether a setting passes on one task, or None if a missing run could decide that. `without` has no push."""
    if row.missing:
        return None
    if not row.rounds or not _at_most(limits.found, row.found / row.rounds):
        return False
    if without.missing:
        return None
    # A favorite without a behavior is in no place, so nobody knows that it stayed there.
    share = lambda r, unknown: r.left / r.followed if r.followed else unknown
    return _at_most(share(row, 1.0) - share(without, 0.0), limits.dragged)


class Choice(typing.NamedTuple):
    name: str | None  # None as long as nothing can be taken
    numbers: dict | None  # what it changes, named as in rounds.yaml
    text: str


def _numbers(phase, arm):
    """The numbers of a setting that are not the present ones."""
    mine, present = trials.files_of(phase, arm).config, phase.files.config
    flat = lambda config: {**config, **config["rule"], "rule": None, "push": None, "noise": None}
    return {name: value for name, value in flat(mine).items() if value != flat(present)[name]}


def _best(arms, results, cells, limits):
    held = {arm: min(results[cell, arm].behaviors for cell in cells) for arm in arms}
    as_many = [arm for arm in arms if _at_most(max(held.values()) - held[arm], limits.equal)]
    # Not known if the returns of all that landed were no numbers. That is no reason to call it cheap.
    price = lambda row: math.inf if row.price is None else round(row.price, 9)
    # Of equals, min takes the first.
    return min(as_many, key=lambda arm: max(price(results[cell, arm]) for cell in cells))


def choose(phase, results, kind):
    """Applies the rule to what `rows` gives, for the settings of one of the FAMILIES."""
    limits, arms = rule(phase), {cell: [arm for arm in arms if family(phase, arm) == kind]
                                 for cell, arms in planned(phase).items()}
    cells = [cell for cell, mine in arms.items() if mine]
    everybody = list(dict.fromkeys(arm for cell in cells for arm in arms[cell]))
    without = {cell: next(arm for arm in planned(phase)[cell] if family(phase, arm) is None) for cell in cells}
    said = {arm: [passes(results[cell, arm], results[cell, without[cell]], limits)
                  for cell in cells if arm in arms[cell]] for arm in everybody}
    candidates = [arm for arm in everybody if all(arm in arms[cell] for cell in cells)]
    passed = [arm for arm in candidates if all(said[arm])]
    # One that has failed on one task is out, whatever its missing runs on another one would say.
    undecided = [arm for arm in candidates if False not in said[arm] and None in said[arm]]
    elsewhere = [f"`{arm}`" for arm in everybody if arm not in candidates and all(said[arm])]
    aside = (f" Not every task has {' and '.join(elsewhere)}, which passed where it was run. It cannot be taken before "
             "it was run on all of them." if elsewhere else "")
    best = _best(passed, results, cells, limits) if passed else None
    if undecided:
        lacking = list(dict.fromkeys(job for arm in undecided for cell in cells for job in
                                     (*results[cell, arm].lacking, *results[cell, without[cell]].lacking)))
        shown = "; ".join(f"{trials.title(job)}, {job.learner}" for job in lacking[:5])
        more = f" and {len(lacking) - 5} more" if len(lacking) > 5 else ""
        so_far = f"So far it would be `{best}`." if best else "So far no setting passes that has all of its runs."
        return Choice(None, None, f"**Not settled yet.** Runs are missing that could change the choice: {shown}{more}. "
                                  f"{so_far}{aside}")
    if not best:
        return Choice(None, None, "**No setting passes.** None is taken, and the present values stay what they are, "
                                  f"which is guesses. The limits are not moved to let one pass.{aside}")
    numbers = _numbers(phase, best)
    put = (f"configs/rounds.yaml gets {', '.join(f'{name}: {value:g}' for name, value in numbers.items())}." if numbers
           else "The present values stay in configs/rounds.yaml.")
    others = [f"`{arm}`" for arm in passed if arm != best]
    beaten = f" Also passed: {', '.join(others)}." if others else " No other setting passed."
    return Choice(best, numbers, f"**`{best}` is taken.** {put}{beaten}{aside}")


# The report


def table(phase, results, cell):
    limits, lines = rule(phase), []
    arms = planned(phase)[cell]
    without = results[cell, next(arm for arm in arms if family(phase, arm) is None)]
    for arm in arms:
        row = results[cell, arm]
        lost = f"{row.missing} run{'s' if row.missing > 1 else ''} missing" if row.missing else ""
        verdict = {True: "**yes**", False: "no", None: f"not known, {lost or 'as `no push` is not finished'}"}
        said = ("-" + (f", {lost}" if lost else "") if family(phase, arm) is None
                else verdict[passes(row, without, limits)])
        far = "-" if row.distance is None else f"{show(row.distance)}, at most {show(row.farthest)}"
        paid = "-" if row.given_up is None else f"{show(row.price, '.1f')} epsilon ({100 * row.given_up:.0f}%)"
        lines.append([arm, f"{row.away} of {row.placed}", far, f"{row.runs_away} of {row.runs}",
                      f"{row.back} of {row.away}", f"{row.found} of {row.rounds}", show(row.behaviors),
                      show(row.vendi), paid, f"{row.left} of {row.followed}", said])
    return trials.table(["Setting", "Away when exploring ended", "How far", "Runs in which one was",
                         "Back in the band", "Rounds with one", "Behaviors held", "Vendi score",
                         "Given up while exploring", "The favorite left its place", "Passes"], lines)


def _whether_anybody_left(phase, results):
    """The worry that the sweep began with, answered for the setting that changes nothing."""
    present = next(arm for arm in phase.config["arms"] if family(phase, arm) == "push" and not _numbers(phase, arm))
    where = " and ".join(f"in {row.runs_away} of {row.runs} runs on {title(cell)}"
                         for (cell, arm), row in results.items() if arm == present and row.runs)
    return (f"With the present values a challenger was away from the favorite when exploring ended {where}." if where
            else "No run with the present values has finished yet.")


def report(phase, found):
    """The text of reports/phase_4_push.md. The rule and what it chose stand at its end."""
    limits, results = rule(phase), rows(phase, found)
    choices = {kind: choose(phase, results, kind).text for kind in FAMILIES}
    seeds = max(row.runs + row.missing for row in results.values())
    lines = ["# Phase 4, first part: setting the push", "", trials.progress(phase, found), "", EXPECTED, "",
             f"**What came out.** {_whether_anybody_left(phase, results)} {choices['push']}", "",
             NO_REWARD, "", NOT_SWEPT, "", NOT_SHOWN.format(seeds=seeds), "",
             "## What every setting did", "", TERMS.format(counted=100 * (1 - limits.left_out)), ""]
    for cell in planned(phase):
        lines += [f"### {title(cell)}", "", *table(phase, results, cell)]
    lines += ["## Benchmark", "", *trials.benchmark(phase, found), "## The choice", "",
              RULE.format(found=100 * limits.found, dragged=100 * limits.dragged, equal=limits.equal), ""]
    for kind, words in FAMILIES.items():
        lines += [f"{words}: {choices[kind]}", ""]
    return "\n".join(lines)
