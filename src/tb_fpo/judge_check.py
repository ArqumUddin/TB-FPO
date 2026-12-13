"""The offline check of a judge (Section 7.1 of the proposal), and what the VLM stage would ask.

The VLM is only used if it is clearly better than chance at the distances the ring will use.
"""

import math
import typing

import numpy as np

from tb_fpo import strips
from tb_fpo.judge import Clip, Unreadable


class Pair(typing.NamedTuple):
    first: Clip
    second: Clip
    distance: float  # D between the two behaviors, in the same units as the edges given to `check`
    human: int | None = None  # which clip a person chose, 0 or 1, where somebody was asked


class Share(typing.NamedTuple):
    value: float  # not a number if it rests on no pair
    pairs: int


class Check(typing.NamedTuple):
    accuracy: Share  # against the hidden utility
    agreement: Share  # the same clip named in both orders
    by_distance: dict  # accuracy for every range (from, to)
    against_human: Share  # the judge's accuracy if people are right
    human_accuracy: Share  # people's accuracy if the hidden utility is right
    unreadable: int  # questions without a clear answer, after all tries


def _share(values):
    return Share(float(np.mean(values)) if len(values) else math.nan, len(values))


def _ask(judge, first, second):
    try:
        return judge.compare(first, second)
    except Unreadable:
        return None  # counted by the caller. The judge keeps the reply


def check(judge, pairs, edges):
    """Asks about every pair once in each order.

    An answer is right if it names the clip of higher hidden utility. A pair's score is the
    mean of its two answers, so a judge that always picks the first strip scores one half.
    """
    if any(pair.distance < edges[0] for pair in pairs):
        raise ValueError(f"a pair has a distance below the first edge, {edges[0]}")
    ranges = list(zip(edges, [*edges[1:], math.inf]))
    right, agree, by_distance = [], [], {r: [] for r in ranges}
    like_human, human_right, unreadable = [], [], 0
    for first, second, distance, human in pairs:
        answer, swapped = _ask(judge, first, second), _ask(judge, second, first)
        better = None if first.utility == second.utility else int(second.utility > first.utility)
        if human is not None and better is not None:
            human_right.append(human == better)
        lost = (answer is None) + (swapped is None)
        unreadable += lost
        if lost:
            # One answer alone would carry the pull of its order into every number.
            continue
        chosen = (answer, 1 - swapped)  # in terms of the pair, whatever the order was
        agree.append(chosen[0] == chosen[1])
        if human is not None:
            like_human.append(np.mean([c == human for c in chosen]))
        if better is not None:
            score = np.mean([c == better for c in chosen])
            right.append(score)
            by_distance[next(r for r in ranges if r[0] <= distance < r[1])].append(score)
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


def _number(setting):
    """A setting's value. One that is not known yet is written as {guess: value}."""
    return setting["guess"] if isinstance(setting, dict) else setting


def _questions(comparisons, grades):
    # A comparison shows two strips and a grade shows one.
    return {"comparisons": comparisons, "grades": grades, "calls": comparisons + grades,
            "images": 2 * comparisons + grades}


def estimate(plan):
    """Questions per task, for the offline check and for the final runs. At most, if every reply can be read."""
    offline, final = plan["check"], plan["final_runs"]
    K, M, rounds = (_number(final[k]) for k in ("K", "M", "rounds"))
    pairs = len(offline["distance_edges"]) * _number(offline["pairs_per_bin"])
    runs = {name: _number(cell["seeds"]) * len(cell.get("rungs", [None])) for name, cell in final["tasks"].items()}
    return ({name: _questions(2 * pairs, 0) for name in offline["tasks"]},
            {name: _questions(n * rounds * M * (K - 1), n * rounds) for name, n in runs.items()})


def request(plan):
    """The estimate as a text for the owner, with every number it rests on."""
    offline, final = plan["check"], plan["final_runs"]
    K, M, rounds = (_number(final[k]) for k in ("K", "M", "rounds"))

    def source(label, setting):
        return f"| {label} | {_number(setting)} | {'**guess**' if isinstance(setting, dict) else 'chosen'} |"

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
    tries = _number(plan["tries"])
    shown = {name: size(plan["strips"][name]) for name in {**dict.fromkeys(offline["tasks"]), **final["tasks"]}}
    seeds = [source(f"Seeds, {name}" + (f", on each of {len(cell['rungs'])} rungs" if "rungs" in cell else ""),
                    cell["seeds"]) for name, cell in final["tasks"].items()]
    return "\n".join([
        "# Phase 7: what the VLM judge would be asked", "",
        "Nothing has been sent. Every question is a paid call and waits for approval of a budget. "
        "This text has no price in it, as none has been looked up.", "",
        "## The numbers behind the estimate", "",
        "A guess stays one until Phase 6, or for the pairs the census of Phase 2, has been run.", "",
        "| Number | Value | Source |", "|---|---|---|",
        source("Pairs per distance range", offline["pairs_per_bin"]),
        source("Distance ranges", len(offline["distance_edges"])), *seeds, source("Labels, K", final["K"]),
        source("Answers per pairing, M", final["M"]), source("Rounds per run", final["rounds"]),
        source("Tries per question", plan["tries"]), "",
        "## The offline check", "", "Every pair is asked about once in each order, with two strips per question.", "",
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
