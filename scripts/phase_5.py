"""Phase 5: runs the whole method with the simulated judge, on the point mass first and then on the walker."""

from tb_fpo import trials
from tb_fpo.trials import loud, show

EXPECTED = """**What was expected.** The run ends because it is confident, with the wanted behavior as its favorite and
a final policy inside the band. The simulated judge gives the right answer {right:.0f}% of the time. No switch takes a
label whose return is more than epsilon below the best that any favorite had, which the code checks every time."""

NOT_SHOWN = """**What this does not show.** How a real judge would do, as this one knows the hidden utility and is
wrong at random. Which part of the method did the work, as nothing was switched off. How often it works, as {seeds}
seeds are no rate, and Phase 6 has more. The point mass is a check of the loop and not a result."""

ENDED = """The hidden utility is 0 for the unwanted and 1 for the wanted one of two motions (configs/rounds.yaml).
Neither the reward nor the method sees it. A behavior counts as the wanted one from y_stop on, the grade at which the
method may stop. The first two columns after the seed are those of the final policy, after the closing stage. Inside
the band means a return of at most epsilon below the best that any favorite had."""

ROUNDS = """Radius, realized radius and moves are in units of delta. The realized radius is the distance from the
favorite to the farthest label that was measured. Confidence, radius, accuracy and directedness are what the round ran
with, so they come from the rounds before it. The accuracy is how often the direction model names the winner of one
verdict when it is fitted to all the others, and 0.50 is a guess. `The favorite moved` is how far the favorite of the
round ended from where it was one round before. From 1 on, in **bold**, it became another behavior without anybody
having chosen that."""

ENDS = {"confident": "confident in a favorite with good grades", "budget": "the judge's budget is spent",
        "simulation budget": "the simulation budget is spent"}


def is_wanted(trial, utility):
    return utility >= trial.settings["y_stop"]


def preferred(entry):
    """The hidden utility of the favorite that a round leaves behind."""
    return entry["utility"][str(trials.chosen(entry))]


def how_it_ended(trial):
    last, by = trial.log[-1], [e["by"] for e in trial.log]
    first = next((e["round"] for e in trial.log if is_wanted(trial, preferred(e))), "never")
    tail = [len(trial.log), last["total_calls"], by.count("return"), by.count("judge")]
    if not trial.outcome:
        middle = ["not finished", show(preferred(last)), first, "-", "-", "-"]
    else:
        result, utility = trial.outcome["result"], trial.outcome["utility"]
        limit = show(result["J_ref"] - trial.settings["epsilon"], ".1f")
        middle = ["yes" if is_wanted(trial, utility) else "**no**", show(utility), first,
                  f"**no**, the band starts at {limit}" if result["slipped"] else "yes", show(result["J"], ".1f"),
                  ENDS[result["stop"]] + ("" if result["acceptable"] else ", no acceptable behavior found")]
    return [trials.title(trial.job, seed=False), trial.job.seed, *middle, *tail]


def outcome(done):
    if not done:
        return "No run has finished yet."
    n, results = len(done), [t.outcome["result"] for t in done]
    ends = [r["stop"] for r in results]
    silent = sum(not any(e["votes"] for e in t.log) for t in done)
    found, inside = sum(is_wanted(t, t.outcome["utility"]) for t in done), sum(not r["slipped"] for r in results)
    text = (f"The wanted behavior was the favorite at the end in {found} of {n} finished runs. The final policy was "
            f"inside the band in {inside} of {n}. Why they stopped: "
            + ", ".join(f"{words} ({ends.count(end)})" for end, words in ENDS.items() if end in ends) + ".")
    if silent:
        text += f" In {silent} of {n} no label ever tied with the favorite, so the judge had nothing to compare."
    return text


def round_by_round(trial):
    s, seen, rows = trial.settings, 0, []
    for e, move in zip(trial.log, trials.moves(trial.log, s["delta"])):
        new, realized = e["installed"], e["realized_radius"]
        by = {None: "-", "return": f"label {new}, by return",
              "judge": f"label {new}, by the judge ({e['votes'].get(str(new))} of {s['M']})"}[e["by"]]
        rows.append([e["round"], e["favorite"], by, show(e["c"]), show(e["rho"] / s["delta"]),
                     show(None if realized is None else realized / s["delta"]),
                     f"{e['calls']} ({e['total_calls']} in all)",
                     f"{show(e['accuracy'])} of {seen}" if seen else "no verdict yet", show(e["eta"]), loud(move.moved),
                     show(e["J"][trials.chosen(e)], ".1f"), show(preferred(e))])
        seen += sum(v is not None for v in e["votes"].values())  # they steer the next round, not this one
    return trials.table(["Round", "Favorite", "Replaced by", "Confidence c", "Radius rho", "Realized radius",
                         "Judge's calls", "Accuracy of the direction model", "Directedness", "The favorite moved",
                         "Return after the round", "Hidden utility after the round"], rows)


def report(phase, found):
    shown = [t for t in found if t.log]
    lines = ["# Phase 5: the rule", "", trials.progress(phase, found), "",
             EXPECTED.format(right=100 * phase.files.config["p"]), "",
             f"**What came out.** {outcome([t for t in found if t.outcome])}", "",
             NOT_SHOWN.format(seeds=len(phase.config["seeds"])), "",
             "## How every run ended", "", ENDED, "",
             *trials.table(["Task", "Seed", "Wanted behavior at the end", "Hidden utility",
                            "First the favorite after round", "Inside the band", "Return", "Why it stopped", "Rounds",
                            "Judge's calls", "Switches by return", "By the judge"], map(how_it_ended, shown)),
             "## Round by round", "", ROUNDS, ""]
    for t in shown:
        lines += [f"### {trials.title(t.job)}", "", *round_by_round(t)]
    return "\n".join([*lines, "## Benchmark", "", *trials.benchmark(phase, found)])


if __name__ == "__main__":
    trials.main(__file__, __doc__, report)
