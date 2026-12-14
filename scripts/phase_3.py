"""Phase 3: trains K labels in one network without any push, and measures each of them."""

import itertools
import string

import numpy as np

from tb_fpo import census, trials
from tb_fpo.trials import show

EXPECTED = """**What was expected.** One network trains {K} labels at once, and each of them can be measured on its
own. Nothing asks them to differ, so they should end up doing the same. Phase 4 is compared with this."""

NOT_SHOWN = """**What this does not show.** Whether labels can be kept apart, which is Phase 4, and whether a behavior
is a good one, as nobody was asked. Labels that differ here do so by chance, like the seeds in Phase 2. {seeds} seeds
say little about how often that happens."""

HELD = """A label is held if its return is within epsilon of the best that any favorite had and its episodes are alike
(spread of at most half a delta). A run in which no label is like that holds none. Two labels are two behaviors if they
are at least delta apart. The Vendi score counts the same thing without a sharp limit. All distances are in units of
delta."""

LABELS = """Measured after the last round, without noise and from the same start states for all labels of a run. Labels
are numbered from 0, as in the logs. The same letter in one run means the same behavior, and the letters of two runs
have nothing to do with each other. `mixed` is a label whose episodes are not alike, and `none` one whose episodes all
ended too early to have a behavior. Spread and distance are in units of delta."""


def behaviors(entry, delta):
    """A letter per label, the same one for labels that do the same by the rule of the gate."""
    z, spread = np.array(entry["z"]), np.array(entry["spread"])
    single = np.flatnonzero(spread <= delta / 2)
    names = ["mixed" if np.isfinite(s) else "none" for s in spread]
    groups = census.group(z[single], np.nextafter(delta, 0)).tolist()
    for k, group in zip(single, groups):
        names[k] = string.ascii_uppercase[list(dict.fromkeys(groups)).index(group)]
    return names


def farthest(entry, delta):
    """The distance of the two labels that are farthest apart."""
    known = np.array(entry["z"])[np.isfinite(entry["spread"])]
    return max((float(census.distance(a, b)) / delta for a, b in itertools.combinations(known, 2)), default=None)


def held(trial):
    last, s = trial.log[-1], trial.settings
    return [trials.title(trial.job, seed=False), trial.job.seed, last["behaviors"], f"{len(last['held'])} of {s['K']}",
            show(last["vendi"]), show(farthest(last, s["delta"])), " ".join(str(e["behaviors"]) for e in trial.log)]


def labels(trial):
    """One row per label, as it was measured at the end of the last round."""
    last, delta = trial.log[-1], trial.settings["delta"]
    z, known, favorite = np.array(last["z"]), np.isfinite(last["spread"]), trials.chosen(last)

    def row(k, name):
        spread = last["spread"][k] / delta if known[k] else None
        away = float(census.distance(z[k], z[favorite])) / delta if known[k] and known[favorite] else None
        return [trial.job.seed, k, show(last["J"][k], ".1f"), name, show(spread), show(away),
                "yes" if k in last["held"] else "no"]
    return [row(k, name) for k, name in enumerate(behaviors(last, delta))]


def outcome(done):
    if not done:
        return "No run has finished yet."
    n = [t.log[-1]["behaviors"] for t in done]
    return (f"Of {len(n)} finished runs, {sum(x == 1 for x in n)} held a single behavior in the end, "
            f"{sum(x > 1 for x in n)} held more than one and {sum(x == 0 for x in n)} held none. The most that one run "
            f"held was {max(n)}.")


def report(phase, found):
    shown = [t for t in found if t.log]
    lines = ["# Phase 3: labels without the push", "", trials.progress(phase, found), "",
             EXPECTED.format(K=phase.files.config["rule"]["K"]), "",
             f"**What came out.** {outcome([t for t in found if t.outcome])}", "",
             NOT_SHOWN.format(seeds=len(phase.config["seeds"])), "",
             "## How many behaviors the labels hold", "", HELD, "",
             *trials.table(["Task", "Seed", "Behaviors held", "Labels held", "Vendi score", "Farthest two labels",
                            "Behaviors held, round by round"], map(held, shown)),
             "## Every label", "", LABELS, ""]
    for _, runs in itertools.groupby(shown, key=lambda t: t.job[:2]):
        runs = list(runs)
        s = runs[0].settings
        lines += [f"### {trials.title(runs[0].job, seed=False)}", "",
                  f"Epsilon is {s['epsilon']:.3g} in units of return, and delta is {s['delta']:.3g}.", "",
                  *trials.table(["Seed", "Label", "Return", "Behavior", "Spread", "Distance from the favorite", "Held"],
                                [row for t in runs for row in labels(t)])]
    return "\n".join([*lines, "## Benchmark", "", *trials.benchmark(phase, found)])


if __name__ == "__main__":
    trials.main(__file__, __doc__, report)
