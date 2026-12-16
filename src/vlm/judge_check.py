"""The offline check of a judge (Section 7.1 of the proposal), and what the VLM stage would ask."""

import math
import typing

import numpy as np

from src.method.judge import Clip, Unreadable
from src.vlm import strips


class Pair(typing.NamedTuple):
    """Two clips, their distance in the units of the edges given to `check`, and which one a person chose."""
    first: Clip
    second: Clip
    distance: float
    human: int | None = None


class Share(typing.NamedTuple):
    """A share and what it rests on. Not a number if that is no pair."""
    value: float
    pairs: int


class Check(typing.NamedTuple):
    """The judge against the hidden utility and against people, and how often both orders agreed."""
    accuracy: Share
    agreement: Share
    by_distance: dict
    against_human: Share
    human_accuracy: Share
    unreadable: int


def _share(values):
    return Share(float(np.mean(values)) if len(values) else math.nan, len(values))


def _ask(judge, first, second):
    try:
        return judge.compare(first, second)
    except Unreadable:
        return None


def ranges(pairs, edges):
    """The distance ranges that the edges mark, the last one without end."""
    if any(pair.distance < edges[0] for pair in pairs):
        raise ValueError(f"a pair has a distance below the first edge, {edges[0]}")
    return list(zip(edges, [*edges[1:], math.inf]))


def check(judge, pairs, edges):
    """Asks about every pair once in each order."""
    ranges(pairs, edges)
    return score(pairs, [(_ask(judge, p.first, p.second), _ask(judge, p.second, p.first)) for p in pairs], edges)


def score(pairs, answers, edges):
    """The check from the answers about every pair, as given and then swapped, None where a reply was unreadable."""
    spans = ranges(pairs, edges)
    right, agree, by_distance = [], [], {r: [] for r in spans}
    like_human, human_right, unreadable = [], [], 0
    for (first, second, distance, human), (answer, swapped) in zip(pairs, answers, strict=True):
        better = None if first.utility == second.utility else int(second.utility > first.utility)
        if human is not None and better is not None:
            human_right.append(human == better)
        lost = (answer is None) + (swapped is None)
        unreadable += lost
        if lost:
            continue
        chosen = (answer, 1 - swapped)
        agree.append(chosen[0] == chosen[1])
        if human is not None:
            like_human.append(np.mean([c == human for c in chosen]))
        if better is not None:
            share = np.mean([c == better for c in chosen])
            right.append(share)
            by_distance[next(r for r in spans if r[0] <= distance < r[1])].append(share)
    return Check(_share(right), _share(agree), {r: _share(v) for r, v in by_distance.items()},
                 _share(like_human), _share(human_right), unreadable)


def report(result):
    """The check as a table. Every share comes with the number of pairs it rests on."""
    def row(label, share):
        return f"| {label} | {f'{share.value:.2f}' if share.pairs else 'not measured'} | {share.pairs} |"

    def name(low, high):
        return f"{low:g} and more" if high == math.inf else f"{low:g} to {high:g}"

    return "\n".join(["| Quantity | Share | Pairs |", "|---|---|---|",
                      row("Accuracy against the hidden utility", result.accuracy),
                      row("Agreement with itself, order swapped", result.agreement),
                      *(row(f"Accuracy at distance {name(*r)}", share) for r, share in result.by_distance.items()),
                      row("Accuracy against human labels", result.against_human),
                      row("Human labels against the hidden utility", result.human_accuracy), "",
                      f"{result.unreadable} questions got no answer that could be read. Their pairs are left out "
                      "above."])


def number(setting):
    """A setting's value. One that is not known yet is written as {guess: value}."""
    return setting["guess"] if isinstance(setting, dict) else setting


def _questions(comparisons, grades):
    return {"comparisons": comparisons, "grades": grades, "calls": comparisons + grades,
            "images": 2 * comparisons + grades}


def estimate(plan):
    """Questions per task, for the offline check and for the final runs. At most, if every reply can be read."""
    offline, final = plan["check"], plan["final_runs"]
    K, M, rounds = (number(final[k]) for k in ("K", "M", "rounds"))
    pairs = len(offline["distance_edges"]) * number(offline["pairs_per_bin"])
    runs = {name: number(cell["seeds"]) * len(cell.get("levels", [None])) for name, cell in final["tasks"].items()}
    return ({name: _questions(2 * pairs + offline.get("repeats", 0), 0) for name in offline["tasks"]},
            {name: _questions(n * rounds * M * (K - 1), n * rounds) for name, n in runs.items()})


def request(plan):
    """The estimate as a text for the owner, with every number it rests on."""
    offline, final = plan["check"], plan["final_runs"]
    K, M, rounds = (number(final[k]) for k in ("K", "M", "rounds"))

    def source(label, setting):
        return f"| {label} | {number(setting)} | {'**guess**' if isinstance(setting, dict) else 'chosen'} |"

    def table(rows):
        total = {k: sum(row[k] for row in rows.values()) for k in _questions(0, 0)}
        lines = ["| Task | Comparisons | Grades | Calls | Images |", "|---|---|---|---|---|"]
        lines += [f"| {name} | " + " | ".join(f"{n:,}" for n in row.values()) + " |"
                  for name, row in {**rows, "**Total**": total}.items()]
        return lines, total

    def size(strip):
        width, height = strips.size(strip)
        return f"{width} x {height} with {strip['frames']} frames"

    (check_lines, check_total), (final_lines, final_total) = map(table, estimate(plan))
    calls, images = (check_total[k] + final_total[k] for k in ("calls", "images"))
    tries = number(plan["tries"])
    shown = {name: size(plan["strips"][name]) for name in {**dict.fromkeys(offline["tasks"]), **final["tasks"]}}
    seeds = [source(f"Seeds, {name}" + (f", on each of {len(cell['levels'])} levels" if "levels" in cell else ""),
                    cell["seeds"]) for name, cell in final["tasks"].items()]
    return "\n".join([
        "# What the VLM judge would be asked", "",
        "Nothing has been sent. Every question is a paid call and waits for approval of a budget. "
        "This text has no price in it, as none has been looked up.", "",
        "## The numbers behind the estimate", "",
        "A guess stays one until the controls have been run, or for the pairs the census.", "",
        "| Number | Value | Source |", "|---|---|---|",
        source("Pairs per distance range", offline["pairs_per_bin"]),
        source("Distance ranges", len(offline["distance_edges"])), *seeds, source("Labels, K", final["K"]),
        source("Answers per pairing, M", final["M"]), source("Rounds per run", final["rounds"]),
        source("Tries per question", plan["tries"]), "",
        "## The offline check", "", "Every pair is asked about once in each order, with two strips per question, and "
        f"{offline.get('repeats', 0)} of these questions once more, to see if the answer stays the same.", "",
        *check_lines, "", "## The final runs, at most", "",
        "Runs times rounds times M(K-1) comparisons of two strips, and one grade of one strip per round. That is "
        f"up to {M * (K - 1) + 1} questions a round and {rounds * (M * (K - 1) + 1):,} a run. It is fewer whenever a "
        "challenger does not tie, when tied ones are grouped, and when return decides.", "",
        *final_lines, "", "## Together, at most", "",
        f"{calls:,} calls with {images:,} images, if every reply can be read at once. An image is one strip. "
        "In pixels: " + ", ".join(f"{name} {s}" for name, s in shown.items()) + ".", "",
        f"A question whose reply cannot be read is sent again, up to {tries} tries in all. If every question needed "
        f"all of them, that would make {tries * calls:,} calls with {tries * images:,} images. A round only starts "
        f"while its own worst case, {tries * (M * (K - 1) + 1)} questions a round, still fits into the budget.", ""])
