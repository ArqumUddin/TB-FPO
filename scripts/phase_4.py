"""Phase 4: trains every seed with the push and without it, and compares what the labels hold."""

import itertools
import typing

from tb_fpo import trials
from tb_fpo.trials import loud, show

EXPECTED = """**What was expected.** With the push the labels hold more behaviors than without it, all within epsilon
of the best return. The favorite stays where it is. Only challengers are pushed, and it is tied to its own place."""

NOT_SHOWN = """**What this does not show.** Whether a behavior is a good one, as nobody was asked: return alone chose
the favorite. Only one setting of the push was tried (rho_max is {rho_max:g} delta and e_max is {e_max:g} epsilon, both
first guesses), so a failure may come from these numbers and not from the idea. With {seeds} seeds a small difference
can be chance."""

DRAGGED = """The favorite has left its place if it ended a round at least delta away from where it was one round
before. By the method's own measure it has then become another behavior, and nobody chose that. It also moves because
it is still learning, above all in the first rounds, so only the difference between the two runs of a pair counts. They
differ in nothing but the push, and only challengers are pushed. More with the push than without it therefore means
that **the push on the challengers drags the favorite along**."""

MOVES = """All distances are in units of delta, and those of 1 or more are **bold**. Many small steps never look large
in one round, but they show in the distance from where the label was when it became the favorite. Below the band means
a return of more than epsilon under the best that any favorite had."""

HELD = """These are the labels within epsilon of the best return whose episodes are alike. They count as two behaviors
where they are at least delta apart. The Vendi score counts the same thing without a sharp limit."""

ROUNDS = """How many behaviors are held at the end of each round, how far its favorite has moved since the round before
(in units of delta, **bold** from 1 on), and what that favorite earned. `replaced` means that another label took over
after that. A dash means that it is not known: nothing was measured before the first round, and a label without a
behavior is in no place."""

NO_PAIR = "No pair of runs has finished yet."


class Drag(typing.NamedTuple):
    """What became of the favorites of one run."""
    left: int  # rounds in which one left its place
    rounds: int  # rounds for which that is known
    largest: float | None
    farthest: float | None
    below: int


def drag(trial):
    s, found = trial.settings, trials.moves(trial.log, trial.settings["delta"])
    moved, since = ([getattr(m, name) for m in found if getattr(m, name) is not None] for name in ("moved", "since"))
    return Drag(sum(x >= 1 for x in moved), len(moved), max(moved, default=None), max(since, default=None),
                # Asked this way round, a return that is not a number is below too.
                sum(not m.J >= e["J_ref"] - s["epsilon"] for m, e in zip(found, trial.log)))


def pairs(phase, found):
    """The two runs of every task, rung and seed, first the one with the push. None for one without any round yet."""
    arms, by_job = phase.config["arms"], {t.job: t for t in found if t.log}
    on, off = (next(name for name, arm in arms.items() if arm["push"] is push) for push in (True, False))
    both = dict.fromkeys((job._replace(learner=on), job._replace(learner=off)) for job in by_job)
    return [tuple(map(by_job.get, jobs)) for jobs in both]


def verdict(finished):
    """Whether the favorite moves more with the push, in one sentence."""
    drags = [[drag(pair[i]) for pair in finished] for i in (0, 1)]
    left, rounds = ([sum(getattr(d, name) for d in arm) for arm in drags] for name in ("left", "rounds"))
    on, off = (a / max(b, 1) for a, b in zip(left, rounds))
    return (f"The favorite left its place {'more' if on > off else 'no more'} often with the push than without it: in "
            f"{left[0]} of {rounds[0]} rounds against {left[1]} of {rounds[1]}.")


def held(finished):
    ends, n = [[t.log[-1]["behaviors"] for t in pair] for pair in finished], len(finished)
    more, fewer = sum(a > b for a, b in ends), sum(a < b for a, b in ends)
    on, off = (sum(pair[i].log[-1]["vendi"] for pair in finished) / n for i in (0, 1))
    return (f"In {more} of {n} pairs of runs the labels held more behaviors with the push than without it in the end, "
            f"in {fewer} fewer and in {n - more - fewer} as many. The mean Vendi score was {on:.2f} with the push and "
            f"{off:.2f} without.")


def unequal(finished):
    """A warning if the two runs of a pair differ in more than the push."""
    n = sum(set(a.commits) != set(b.commits) or a.settings != b.settings for a, b in finished)
    return [f"**In {n} of {len(finished)} pairs the two runs do not have the same code and settings, so more than the "
            "push differs between them.**", ""] if n else []


def favorites(found):
    rows = []
    for pair in found:
        for name, t in zip(("on", "off"), pair):
            if t:
                d, last = drag(t), t.log[-1]
                rows.append([trials.title(t.job, seed=False), t.job.seed, name, f"{d.left} of {d.rounds}",
                             loud(d.largest), loud(d.farthest), f"{d.below} of {len(t.log)}",
                             show(last["J"][last["favorite"]], ".1f")])
    return trials.table(["Task", "Seed", "Push", "Rounds in which it left its place", "Largest move in one round",
                         "Farthest from where it became the favorite", "Rounds below the band", "Last return"], rows)


def counts(found):
    rows = []
    for pair in found:
        job = next(t.job for t in pair if t)
        each = lambda number: [show(number(t.log) if t else None) for t in pair]
        rows.append([trials.title(job, seed=False), job.seed, *(t.log[-1]["behaviors"] if t else "-" for t in pair),
                     *each(lambda log: sum(e["behaviors"] for e in log) / len(log)),
                     *each(lambda log: log[-1]["vendi"])])
    return trials.table(["Task", "Seed", "Held in the end, push on", "off", "Mean over the rounds, on", "off",
                         "Vendi score in the end, on", "off"], rows)


def round_by_round(pair):
    """One row per round, with both runs side by side."""
    def cells(trial):
        for e, move in zip(trial.log, trials.moves(trial.log, trial.settings["delta"])):
            earned = show(move.J, ".1f") + (", replaced" if e["installed"] is not None else "")
            yield e["behaviors"], show(e["vendi"]), loud(move.moved), earned
    runs = itertools.zip_longest(*(cells(t) if t else () for t in pair), fillvalue=("-",) * 4)
    return trials.table(["Round", "Behaviors held, push on", "off", "Vendi score, on", "off", "The favorite moved, on",
                         "off", "Its return, on", "off"],
                        [[n, *itertools.chain(*zip(on, off))] for n, (on, off) in enumerate(runs)])


def report(phase, found):
    both = pairs(phase, found)
    finished = [pair for pair in both if all(t and t.outcome for t in pair)]
    moved = f"**{verdict(finished)}**" if finished else NO_PAIR
    lines = ["# Phase 4: the push", "", trials.progress(phase, found), "", *unequal(finished), EXPECTED, "",
             f"**What came out.** {f'{held(finished)} ' if finished else ''}{moved}", "",
             NOT_SHOWN.format(**phase.files.config, seeds=len(phase.config["seeds"])), "",
             "## Is the favorite dragged along?", "", moved, "", DRAGGED, "", MOVES, "", *favorites(both),
             "## Behaviors held", "", HELD, "", *counts(both),
             "## Round by round", "", ROUNDS, ""]
    for pair in both:
        lines += [f"### {trials.title(next(t.job for t in pair if t))}", "", *round_by_round(pair)]
    return "\n".join([*lines, "## Benchmark", "", *trials.benchmark(phase, found)])


if __name__ == "__main__":
    trials.main(__file__, __doc__, report)
