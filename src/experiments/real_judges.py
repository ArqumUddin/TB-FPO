"""The report of a study whose arms name judges that look (`src/vlm/in_runs.py`): how the method did with each judge,
how right each judge was in its own runs, and what each cost. It has the form of the report of the controls, with the
plain learners beside, and the runs of the simulated judge from the study that `beside` names."""

import statistics
import typing

from src.behavior import measure
from src.experiments import trials
from src.experiments.control_runs import PLAIN, gather
from src.experiments.controls import (COLUMNS, DISTANCES, LOST, MISSING, OVERLAP, ROBOT, SCENE, SCORES, TERMS,
                                      benchmark, lacking, lost_table, more_often, prefrate, score, show_score,
                                      verdicts_of)
from src.experiments.tables import rate, show_rate, table, title
from src.vlm import bench, in_runs, prompts


def applies(study):
    """Whether an arm of the study names a judge that looks."""
    return any(in_runs.named(arm) for arm in study.config.get("arms", {}).values())


class Row(typing.NamedTuple):
    """The runs of one judge on one task and level, as `gather` has them, and the trials they come from."""
    runs: object
    trials: list


def _finished(found, cell, arm):
    return [t for t in found if t.outcome and t.job[:3] == (*cell, arm)]


def simulated(study, cells):
    """The arms of the `beside` study that differ from the judges' arms in nothing but the simulated judge's p, named
    by that p, on the tasks and levels of this study."""
    if "beside" not in study.config:
        return []
    other = trials.read(study.path.parent / study.config["beside"], study.runs.parent)
    without_p = lambda files: {k: v for k, v in trials.flat(files.config).items() if k != "p"}
    ours = [without_p(trials.files_of(study, arm)) for arm in study.config["arms"]]
    found = trials.collect(other)
    data, rows = gather(other, found), []
    for arm, about in other.config["arms"].items():
        files = trials.files_of(other, arm)
        if about["judge"] is True and without_p(files) in ours:
            rows += [Row(runs._replace(name=f"simulated, p = {files.config['p']:g}"), _finished(found, cell, arm))
                     for cell in cells if (runs := data.arm(cell, arm))]
    return rows


def grades(trials_):
    """How often a grade was on the same side of y_stop as the hidden utility of the favorite that it graded."""
    told = [(e["y"] >= t.settings["y_stop"]) == (e["utility"][str(trials.chosen(e))] >= t.settings["y_stop"])
            for t in trials_ for e in t.log if e.get("y") is not None]
    return rate(sum(told), len(told))


QUALITY = {False: SCENE, True: ROBOT}
SEARCH = ["Return shortfall", "Judge's calls", "Switches", "Rounds", "Million steps", "Stopped as confident",
          "Wanted one was once the favorite", "Rounds until the wanted one"]


def _cells(runs, columns):
    plain = runs.name in PLAIN.values()
    return [COLUMNS[name](runs) if not (plain and name == "Stopped as confident") else "-" for name in columns]


def method_table(data, rows):
    lines = []
    for cell in data.cells:
        columns = ["PrefRate", *QUALITY[cell[0] in measure.ROBOTS], *SEARCH]
        shown = [r.runs for r in rows if r.runs.cell == cell] + data.arms(cell, PLAIN.values())
        lines += table(["Task", "Judge", *columns], [[title(*cell), runs.name, *_cells(runs, columns)]
                                                    for runs in shown])
    return lines


def right_table(rows):
    def line(row):
        scores = show_score(verdicts_of(row.runs))
        return [title(*row.runs.cell), row.runs.name, *(scores[name] for name in [*SCORES, "Equally good"]),
                show_rate(grades(row.trials))]
    return table(["Task", "Judge", *SCORES, "Equally good", "Grades on the right side of y_stop"], map(line, rows))


def distance_table(rows):
    def line(row):
        verdicts = verdicts_of(row.runs)
        return [title(*row.runs.cell), row.runs.name, *(
            show_score([v for v in verdicts if v.distance is not None and low <= v.distance < high])[
                "Named the better one"] for low, high in DISTANCES.values())]
    return table(["Task", "Judge", *DISTANCES], map(line, rows))


def _median(values, form):
    return f"{statistics.median(values):{form}}" if values else "-"


def cost_line(name, started):
    """What the calls of one judge took, over the archives of all its runs."""
    spent = [bench.spent(t.folder / in_runs.ARCHIVE) for t in started]
    calls, costs = sum(s.calls for s in spent), [s.cost for s in spent if s.cost is not None]
    seconds = [x for s in spent for x in s.seconds]
    tokens = [[x for s in spent for x in getattr(s, part)] for part in ("tokens_in", "tokens_out")]
    memory = [s.gpu_mib for s in spent if s.gpu_mib]
    done = [t for t in started if t.outcome]
    per_run = [s.cost for t, s in zip(started, spent) if t.outcome and s.cost is not None]
    return [name, len(started), calls, f"{sum(s.unreadable for s in spent)} of {calls}", sum(s.failed for s in spent),
            f"{statistics.median(seconds):.1f} ({min(seconds):.1f} to {max(seconds):.1f})" if seconds else "-",
            " / ".join(_median(x, ",.0f") for x in tokens),
            bench.money(sum(costs)) if costs else "-",
            bench.money(statistics.median(per_run)) if per_run else "-",
            f"{max(memory):,.0f}" if memory else "-",
            _median([(sum(e["seconds"] for e in t.log) + t.outcome["other_seconds"]) / 60 for t in done], ".1f"),
            _median([e["seconds"] for t in started for e in t.log], ".0f"),
            "; ".join(sorted({m for s in spent for m in s.models})) or "-"]


def cost_table(study, found, names):
    return table(["Judge", "Runs", "Calls", "Replies that could not be read", "Calls that failed",
                  "Seconds per call, median (least to most)", "Tokens per call, in / out", "Cost as reported",
                  "Cost per finished run, median", "GPU memory of the model, MiB", "Minutes per finished run, median",
                  "Seconds per round, median", "Model that answered"],
                 [cost_line(name, [t for t in found if t.job.learner == name]) for name in names])


def _share(runs):
    if not runs.ends:
        return f"{runs.name} has no run yet"
    x = prefrate(runs)
    return f"{runs.name} in {x.hits} of {x.n} runs"


def _against(runs, other):
    said = {True: "more often.", False: "**less often.**", None: OVERLAP}[more_often(runs, other)]
    return f"Against {other.name}: {MISSING if lacking(runs, other) else said}"


def headline(data, rows, names):
    lines = []
    for cell in data.cells:
        mine = [r.runs for r in rows if r.runs.cell == cell and r.runs.name in names]
        others = [r.runs for r in rows if r.runs.cell == cell and r.runs.name not in names]
        plain = data.arms(cell, PLAIN.values())
        lines.append(f"- {title(*cell)}: {', '.join(map(_share, [*mine, *others, *plain]))}.")
        compared = [*others, *(runs for runs in plain if runs.name == PLAIN["fpopp"])]
        lines += [f"  - {runs.name}. " + " ".join(_against(runs, other) for other in compared if other.ends)
                  for runs in mine if runs.ends]
    named = [(r.runs, score(verdicts_of(r.runs))["Named the better one"]) for r in rows]
    right = ", ".join(f"{runs.name} {show_rate(x)}" for runs, x in named if x.n)
    return lines + (["", f"How often a verdict named the better of two behaviors: {right}."] if right else [])


ASKED = """**What was asked.** Whether the method still ends in the wanted behavior when a judge that looks takes the
place of the simulated one. Each judge is shown strips of frames and told the task{wish} in words, and it never sees the
hidden utility. Everything else is the method of the arm `TB-FPO` in the controls: the same reward, settings and
seeds."""

NOT_SHOWN = """**What this does not show.** Which judge is better in general. Each judge was asked only about the pairs
that its own runs made, and with five seeds 5 of 5 can be told from 0 of 5 and hardly anything else. A verdict counts as
right if it names the behavior with the higher hidden utility, which configs/{rounds} defines and no judge is told. A
judge can only choose by what the strips show. Claude through its CLI has no seed and no temperature, so its runs
cannot be repeated exactly. The archive in each run's folder (`judge/`) is the record of every question and reply."""

COST = """The cost is what the CLI or Ollama reported for every call in the archives, including calls whose reply could
not be read and calls that failed. Claude's cost is at API prices. On the owner's subscription it counts against the
account's limits instead. A local model costs GPU time and memory beside the run. A minute of a run includes training,
measuring, drawing the strips and waiting for the judge."""


def report(study, found):
    data = gather(study, found)
    names = [name for name, arm in study.config["arms"].items() if in_runs.named(arm)]
    rows = [Row(runs, _finished(found, runs.cell, runs.name)) for cell in data.cells
            for runs in data.arms(cell, names)]
    rows += simulated(study, data.cells)
    beside = f", and the simulated judge's from {study.config['beside']}" if "beside" in study.config else ""
    told = any(prompts.wish(in_runs.judges(study), task) for task, _ in data.cells)
    wish = " and what the person who set it wants" if told else ""
    return "\n".join([
        "# The method with judges that look", "", trials.progress(study, found), "", ASKED.format(wish=wish), "",
        f"**What came out.** How often the method ended in the wanted behavior, inside the band, with each judge"
        f"{beside}, and the plain learners beside:", "", *headline(data, rows, names), "",
        NOT_SHOWN.format(rounds=study.config["rounds"]), "",
        "## How to read the numbers", "", TERMS.format(y_stop=data.y_stop), "",
        "## The method with each judge", "", *method_table(data, rows),
        "## How right each judge was", "",
        "Each verdict is M answers about one pair, as in the controls. A grade is on the right side if it and the "
        "hidden utility of the favorite it graded are both at least y_stop or both below it, as that decides when a "
        "run may stop. The simulated judge's grades are the hidden utility itself. A judge that looks also sees whether "
        "the task is done, which the hidden utility does not measure, so early in a run, before the labels get there, "
        "its low grades count as wrong.", "", *right_table(rows),
        "The same verdicts, `Named the better one`, by the distance between the two behaviors.", "",
        *distance_table(rows),
        "## What each judge cost", "", COST, "", *cost_table(study, found, names),
        "## Runs that are missing or do not count", "", LOST, "", *lost_table(data),
        "## Benchmark", "", *benchmark(study, found)])
