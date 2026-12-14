"""Which report a config gets, and the one of any study: what its runs ended in, what its labels held, the benchmark."""

import itertools

import numpy as np

from src.behavior import census
from src.experiments import configs, experiment, ladder, push_sweep, tie_census, trials
from src.experiments.runlog import REPO
from src.experiments.trials import STOPS, drag, show, table

ENDED = """Return, band and utility are those of the final policy, after the closing stage. Inside the band means a
return of at most epsilon below the best that any favorite had. The hidden utility is 0 for the unwanted and 1 for the
wanted one of two motions (configs/rounds.yaml), and neither the reward nor the method sees it. A behavior counts as
the wanted one from y_stop on, the grade at which the method may stop. An arm without a judge is not asked about it."""

HELD = """Measured after the last round. A label is held if its return is within epsilon of the best that any favorite
had and its episodes are alike (spread of at most half a delta). Two labels are two behaviors if they are at least delta
apart. The Vendi score counts the same thing without a sharp limit. The distance is in units of delta. The favorite has
left its place if it ended a round at least delta from where it was one round before."""


def is_judged(study, trial):
    return study.config["arms"][trial.job.learner]["judge"]


def is_wanted(trial, utility):
    return utility >= trial.settings["y_stop"]


def preferred(entry):
    """The hidden utility of the favorite that a round leaves behind."""
    return entry["utility"][str(trials.chosen(entry))]


def farthest(entry, delta):
    """The distance of the two labels that are farthest apart."""
    known = np.array(entry["z"])[np.isfinite(entry["spread"])]
    return max((float(census.distance(a, b)) / delta for a, b in itertools.combinations(known, 2)), default=None)


def who(trial):
    return [trials.title(trial.job, seed=False), trial.job.learner, trial.job.seed]


def ending(study, trial):
    last, by, judged = trial.log[-1], [e["by"] for e in trial.log], is_judged(study, trial)
    stop, earned, inside, wanted, utility = "not finished", "-", "-", "-", preferred(last)
    if trial.outcome:
        result, utility = trial.outcome["result"], trial.outcome["utility"]
        stop = STOPS[result["stop"]] + ("" if result["acceptable"] or not judged else ", no acceptable behavior found")
        earned = show(result["J"], ".1f")
        limit = show(result["J_ref"] - trial.settings["epsilon"], ".1f")
        inside = f"**no**, the band starts at {limit}" if result["slipped"] else "yes"
        wanted = "yes" if is_wanted(trial, utility) else "**no**"
    first = next((e["round"] for e in trial.log if is_wanted(trial, preferred(e))), "never")
    return [*who(trial), stop, earned, inside, *((wanted, show(utility), first) if judged else "---"), len(trial.log),
            last["total_calls"], by.count("return"), by.count("judge")]


def held(trial):
    last, s, moved = trial.log[-1], trial.settings, drag(trial)
    return [*who(trial), last["behaviors"], f"{len(last['held'])} of {s['K']}", show(last["vendi"]),
            show(farthest(last, s["delta"])), f"{moved.left} of {moved.rounds}",
            " ".join(str(e["behaviors"]) for e in trial.log)]


def outcome(study, found):
    """What came out, one line for every arm."""
    lines = []
    for arm in study.config["arms"]:
        done = [t for t in found if t.outcome and t.job.learner == arm]
        if not done:
            lines.append(f"- `{arm}`: no run has finished yet.")
            continue
        n, results = len(done), [t.outcome["result"] for t in done]
        behaviors, stops = [t.log[-1]["behaviors"] for t in done], [r["stop"] for r in results]
        words = [f"the final policy was inside the band in {sum(not r['slipped'] for r in results)} of {n} runs",
                 f"the labels held more than one behavior at the end in {sum(b > 1 for b in behaviors)} and none in "
                 f"{sum(b == 0 for b in behaviors)}"]
        if is_judged(study, done[0]):
            silent = sum(not any(e["votes"] for e in t.log) for t in done)
            wanted = sum(is_wanted(t, t.outcome["utility"]) for t in done)
            words += [f"the final policy was the wanted behavior in {wanted}",
                      f"the judge had nothing to compare in {silent}, as no label ever tied with the favorite"]
        why = ", ".join(f"{text} ({stops.count(stop)})" for stop, text in STOPS.items() if stop in stops)
        lines.append(f"- `{arm}`: {', '.join(words)}. Why they stopped: {why}.")
    return lines


def overview(study, found):
    shown = [t for t in found if t.log]
    return "\n".join([
        f"# {study.name.replace('_', ' ').capitalize()}", "", trials.progress(study, found), "",
        *outcome(study, found), "",
        "## What every run ended in", "", ENDED, "",
        *table(["Task", "Arm", "Seed", "Why it stopped", "Return", "Inside the band", "Wanted behavior at the end",
                "Hidden utility", "First the favorite after round", "Rounds", "Judge's calls", "Switches by return",
                "By the judge"], [ending(study, t) for t in shown]),
        "## What the labels held", "", HELD, "",
        *table(["Task", "Arm", "Seed", "Behaviors held", "Labels held", "Vendi score", "Farthest two labels",
                "Rounds in which the favorite left its place", "Behaviors held, round by round"], map(held, shown)),
        "## Benchmark", "", *trials.benchmark(study, found)])


def of_study(study):
    """The report that a study's config asks for.

    Raises if something is wrong with what only the report reads, which should not turn up after the runs.
    """
    if "choice" in study.config:
        push_sweep.rule(study)
        return push_sweep.report
    return ladder.report if "groups" in study.config else overview


def write(config_path, folder=REPO / "reports"):
    """Writes the report of a config from the runs there are, and returns its path."""
    config, path = configs.read(config_path), folder / f"{config_path.stem}.md"
    if "arms" in config:
        study = trials.read(config_path)
        text = of_study(study)(study, trials.collect(study))
    elif "policies" in config:
        text = tie_census.report(config_path)
    else:
        # Written by hand, and kept apart so that the tables can be made again.
        findings = path.with_name(f"{path.stem}_findings.md")
        text = experiment.report(config, experiment.finished(REPO / "runs" / config_path.stem),
                                 findings.read_text() if findings.exists() else "")
    path.write_text(text)
    return path
