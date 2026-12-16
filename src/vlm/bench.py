"""The benchmark of judges (Section 7.1): every judge is asked about the same kept pairs, once in each order, and a
fixed sample of these questions once more. What a judge costs is measured beside how often it is right."""

import json
import math
import os
import statistics
import typing

import numpy as np

from src.experiments import configs, tables
from src.experiments.runlog import start_run
from src.method.judge import SimulatedJudge, Unreadable
from src.vlm import backends, judge_check, pairs, prompts
from src.vlm.vlm import VLMJudge


class Question(typing.NamedTuple):
    """Pair i of a task, as kept or with its clips swapped, and whether it is asked for the second time."""
    pair: int
    swapped: bool
    repeat: bool = False


def questions(n, repeats, seed):
    """Every pair in both orders, then `repeats` of these questions again, drawn with the seed."""
    asked = [Question(i, swapped) for i in range(n) for swapped in (False, True)]
    again = np.sort(np.random.default_rng(seed).choice(len(asked), min(repeats, len(asked)), replace=False))
    return asked + [asked[i]._replace(repeat=True) for i in again]


def answer(judge, pair, question):
    """0 if the judge chose the clip that was shown first, 1 for the second, None if its reply could not be read."""
    shown = (pair.second, pair.first) if question.swapped else (pair.first, pair.second)
    try:
        return judge.compare(*shown)
    except Unreadable:
        return None


def read(entry):
    """The answer in a kept reply as the reader reads it today, or None."""
    if "reply" not in entry:
        return None
    try:
        return {"compare": prompts.read_choice, "grade": prompts.read_grade}[entry["kind"]](entry["reply"])[0]
    except Unreadable:
        return None


def answered(archive):
    """The answers that are kept in a judge's archive, by the number of the question. Each is the first of its
    question's replies that the reader reads today, so a reply that an older reader refused counts as what it says."""
    path = archive / "answers.jsonl"
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    given, before = {}, 0
    for entry in (json.loads(line) for line in lines if line.endswith("\n")):
        kept = (archive / f"{n:06d}.json" for n in range(before + 1, entry["calls"] + 1))
        found = (read(json.loads(p.read_text())) for p in kept if p.exists())
        given[entry["question"]] = next((a for a in found if a is not None), entry["answer"])
        before = entry["calls"]
    return given


def keep(archive, n, question, given, calls):
    """Adds one answer to the archive, on the disk before the next question is asked."""
    with open(archive / "answers.jsonl", "a") as file:
        file.write(json.dumps({"question": n, **question._asdict(), "answer": given, "calls": calls}) + "\n")
        file.flush()
        os.fsync(file.fileno())


def prompted(archive):
    """Every prompt that a question kept in the archive was sent with."""
    return {json.loads(p.read_text())["prompt"] for p in archive.glob("*.json")}


def calls(archive):
    """How many questions were sent from this archive, read or not, including those that failed on their way."""
    return max((int(p.stem) for p in archive.glob("*.json")), default=0)


class Scores(typing.NamedTuple):
    """What a judge did on the pairs of one task."""
    check: judge_check.Check
    complete: int
    pairs: int
    first: list
    same: list


def score(kept, plan, given, edges):
    """The check on the pairs with both orders answered, how often the first clip was chosen, and how often a question
    asked again got the same answer."""
    once = {(q.pair, q.swapped): given[n] for n, q in enumerate(plan) if not q.repeat and n in given}
    both = [i for i in range(len(kept)) if (i, False) in once and (i, True) in once]
    result = judge_check.score([kept[i] for i in both], [(once[i, False], once[i, True]) for i in both], edges)
    again = [(once[q.pair, q.swapped], given[n]) for n, q in enumerate(plan)
             if q.repeat and n in given and (q.pair, q.swapped) in once]
    return Scores(result, len(both), len(kept), [a == 0 for a in once.values() if a is not None],
                  [a == b for a, b in again if a is not None and b is not None])


def simulated(settings, kept, plan):
    """The answers of a simulated judge, which is never archived: it costs nothing and is the same every time."""
    judge = SimulatedJudge(settings["p"], settings["seed"])
    return {n: answer(judge, kept[q.pair], q) for n, q in enumerate(plan)}


class Spent(typing.NamedTuple):
    """What the calls in an archive took: every call, those whose reply could not be read, and those that failed."""
    calls: int
    unreadable: int
    failed: int
    seconds: list
    tokens_in: list
    tokens_out: list
    cost: float | None
    gpu_mib: float | None
    models: list


def spent(archive):
    entries = [json.loads(p.read_text()) for p in sorted(archive.glob("*.json"))]
    about = [e["about"] for e in entries if "about" in e]
    costs = [a["cost_usd"] for a in about if a.get("cost_usd") is not None]
    memory = [a["gpu_memory_mib"] for a in about if a.get("gpu_memory_mib") is not None]
    shown = sorted({", ".join(a["answered_by"]) + (f" {a['digest'][:12]}" if "digest" in a else "")
                    + f", {a['backend']} {a['version']}" for a in about})
    return Spent(len(entries), sum("reply" in e and read(e) is None for e in entries),
                 sum("error" in e and "reply" not in e for e in entries),
                 [e["seconds"] for e in entries if "seconds" in e],
                 [sum(a.get(k) or 0 for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens")) for a in about
                  if a.get("input_tokens") is not None],
                 [a["output_tokens"] for a in about if a.get("output_tokens") is not None],
                 sum(costs) if costs else None, max(memory) if memory else None, shown)


def load(config, folder, task):
    """The kept pairs of a task, refused if the strips that the config describes are not the ones they have."""
    if not (folder / "pairs.json").exists():
        raise SystemExit(f"there are no pairs for {task} in {folder}. Make them with `python main.py judge-pairs`")
    index, kept = pairs.load(folder)
    if index["settings"]["strip"] != json.loads(json.dumps(config["strips"][task])):
        raise SystemExit(f"the strips of the pairs in {folder} are not those that the config describes now")
    return index, kept


def ask(path, config, folder, name, loaded, most=None):
    """Asks a judge every question that its archives do not answer yet, `most` at most, if all fit into its cap."""
    settings, tries, repeats = config["judges"][name], config["tries"], config["check"]["repeats"]
    seed = config["pairs"]["seed"]
    plans = {task: questions(len(kept), repeats, seed) for task, (_, kept) in loaded.items()}
    archives = {task: folder / name / task for task in loaded}
    for task, (index, _) in loaded.items():
        if prompted(archives[task]) - {prompts.comparison(prompts.task(config, task, index["dt"]))}:
            raise SystemExit(f"the archive of {name} on {task} holds answers to another prompt than the one that "
                             f"{path.name} sends today, and the two must not be mixed. Nothing was asked")
    given = {task: answered(archive) for task, archive in archives.items()}
    sent = {task: calls(archive) for task, archive in archives.items()}
    left, budget = {}, most
    for task, plan in plans.items():
        left[task] = [n for n in range(len(plan)) if n not in given[task]][:budget]
        budget = None if budget is None else budget - len(left[task])
    worst = sum(sent.values()) + tries * sum(map(len, left.values()))
    for task in plans:
        print(f"{name}, {task}: {len(left[task])} questions to ask now, {len(given[task])} of {len(plans[task])} "
              f"answered before, {sent[task]} calls so far")
    print(f"{name}: at most {worst} calls in all, if every reply needs all {tries} tries. Its cap is {settings['cap']}")
    if worst > settings["cap"]:
        raise SystemExit(f"{name} would need up to {worst} calls, more than its cap of {settings['cap']}. Nothing was "
                         "asked")
    if not any(left.values()):
        return
    send = backends.backend(settings, config["system"])
    start_run("started", {"judge": name, "settings": settings, "facts": send.facts(), "config": str(path)}, seed,
              folder / name)
    for task, (index, kept) in loaded.items():
        archives[task].mkdir(parents=True, exist_ok=True)
        others = sum(calls(archive) for other, archive in archives.items() if other != task)
        judge = VLMJudge(prompts.task(config, task, index["dt"]), settings["cap"] - others, archives[task], send, tries)
        for n in left[task]:
            question = plans[task][n]
            keep(archives[task], n, question, answer(judge, kept[question.pair], question), judge.calls)


def _rate(share, of=2):
    """A share of answers from one of check's shares of pairs, with its interval. A pair holds `of` answers."""
    return tables.rate(round(share.value * of * share.pairs) if share.pairs else 0, of * share.pairs)


def money(dollars):
    return f"${dollars:,.2f}" if dollars >= 1 else f"${dollars:.4f}"


def _span(low, high):
    return f"{low:g} and more" if high == math.inf else f"{low:g} to {high:g}"


def column(scores, cost):
    """The numbers of one judge on one task, in the order of `rows`. A judge without calls has only the shares."""
    check = scores.check
    shares = [_rate(check.accuracy), _rate(check.agreement, 1), tables.rate(sum(scores.first), len(scores.first)),
              *map(_rate, check.by_distance.values()), tables.rate(sum(scores.same), len(scores.same))]
    shown = [f"{scores.complete} of {scores.pairs}", *map(tables.show_rate, shares)]
    if cost is None:
        return shown + ["-"] * 7
    mean = lambda values: f"{statistics.mean(values):,.0f}" if values else "-"
    return shown + [
        f"{cost.unreadable} of {cost.calls}", f"{cost.failed}",
        f"{statistics.median(cost.seconds):.1f} ({min(cost.seconds):.1f} to {max(cost.seconds):.1f})"
        if cost.seconds else "-",
        f"{mean(cost.tokens_in)} / {mean(cost.tokens_out)}",
        f"{money(cost.cost)} in all, {money(1000 * cost.cost / cost.calls)} per 1,000 calls" if cost.cost else "-",
        f"{cost.gpu_mib:,.0f}" if cost.gpu_mib else "-", "; ".join(cost.models) or "-"]


def rows(edges):
    return ["Pairs answered in both orders", "Accuracy against the hidden utility, of answers",
            "Agreement with itself, order swapped, of pairs", "First clip chosen, of answers",
            *(f"Accuracy at distance {_span(*r)}, of answers" for r in judge_check.ranges([], edges)),
            "Same answer when asked again", "Replies that could not be read, of calls", "Calls that failed",
            "Seconds per call, median (least to most)", "Tokens per call, in / out", "Cost as reported",
            "GPU memory, MiB",
            "Model that answered"]


def _clear(rate):
    """Whether a share is clearly above one half, clearly below, or neither."""
    return "above" if rate.low > 0.5 else "below" if rate.high < 0.5 else None


def drawbacks(name, scores, cost):
    """What the numbers say against a judge on one task, in words."""
    check = scores.check
    if not scores.complete:
        return [f"**{name}** has not answered any pair in both orders yet."]
    said = []
    right = _rate(check.accuracy)
    if right.n and _clear(right) != "above":
        said.append(f"Its accuracy, {tables.show_rate(right)}, is not clearly above chance.")
    for (low, high), share in check.by_distance.items():
        at = _rate(share)
        if at.n and _clear(at) != "above":
            said.append(f"At distance {_span(low, high)} it is not clearly above chance: {tables.show_rate(at)}.")
    if check.agreement.pairs and check.agreement.value < 1:
        changed = round((1 - check.agreement.value) * check.agreement.pairs)
        said.append(f"Swapping the two clips changed its choice in {changed} of {check.agreement.pairs} pairs.")
    first = tables.rate(sum(scores.first), len(scores.first))
    if first.n and _clear(first):
        said.append(f"It chose the clip shown first in {tables.show_rate(first)} of its answers: the order sways it.")
    if scores.same:
        same = sum(scores.same)
        said.append(f"Asked again, it gave the same answer in {same} of {len(scores.same)} questions. " + (
            "Its answers to one question are not independent, so M answers in one order count as one."
            if same == len(scores.same) else "Its answers vary from one asking to the next."))
    if cost:
        if cost.unreadable:
            said.append(f"{cost.unreadable} of {cost.calls} replies could not be read.")
        if cost.failed:
            said.append(f"{cost.failed} of {cost.calls} calls failed on their way.")
        if cost.seconds:
            median = statistics.median(cost.seconds)
            said.append(f"A call took {median:.1f} seconds in the median, {1000 * median / 3600:.1f} hours for 1,000.")
        if cost.cost:
            said.append(f"Its {cost.calls} calls cost {money(cost.cost)} as reported.")
        if cost.gpu_mib:
            said.append(f"The model held up to {cost.gpu_mib:,.0f} MiB of GPU memory.")
    return [f"**{name}**: " + (" ".join(said) if said else "nothing against it in these numbers.")]


KNOWN = {
    "claude": "Claude, through the CLI: it needs the owner's Claude login on this machine, and every question counts "
              "against that account's limits and sends the two images to Anthropic. Besides the question and our "
              "system prompt, the CLI gives the model a line of its own, the empty working folder, the operating "
              "system, the model's name, today's date, and a reminder that holds the account's e-mail address. It "
              "cannot be replayed exactly: "
              "the CLI has no setting for temperature or a seed, so the archived replies are the record. The full "
              "model name is pinned, but what stands behind it, and the CLI itself, can change; the CLI version and "
              "the models that answered are kept with every call.",
    "ollama": "Local models, through Ollama: they need GPU memory on the one GPU that training uses, so they cannot "
              "run beside a run that fills it. The exact weights are named by their digest with every call; pulling "
              "the same tag again can bring other weights. The weights are compressed (their quantization is in the "
              "archive), and the model is smaller than the hosted ones.",
    "simulated": "Simulated judges: not real judges. They know the hidden utility and are right with probability p, "
                 "independently every time. They show what the check reads for a judge that A2 describes exactly.",
}


def report(config, folder, loaded):
    """One table per task, with a column per judge that has answers, and the drawbacks under it."""
    edges, lines = config["check"]["distance_edges"], [
        "# The judges, side by side", "",
        "Every judge was asked about the same pairs, once in each order, and about a fixed sample of these "
        "questions a second time. An interval is the 95% one of Wilson. It counts the two answers about a pair as "
        "two, so it is a little too narrow. Accuracy leaves out pairs that did not get two readable answers.", ""]
    used = set()
    for task, (index, kept) in loaded.items():
        plan = questions(len(kept), config["check"]["repeats"], config["pairs"]["seed"])
        found = ", ".join(f"{r['found']} of {r['wanted']} at {_span(r['from'], r['to'])}"
                          for r in index["ranges"])
        columns, said = {}, []
        for name, settings in config["judges"].items():
            archive = folder / name / task
            if settings["backend"] == "simulated":
                given, cost = simulated(settings, kept, plan), None
            elif (archive / "answers.jsonl").exists():
                given, cost = answered(archive), spent(archive)
            else:
                continue
            used.add(settings["backend"])
            scores = score(kept, plan, given, edges)
            columns[name] = column(scores, cost)
            said += drawbacks(name, scores, cost)
        again = sum(q.repeat for q in plan)
        lines += [f"## {task}", "", f"{len(kept)} pairs of {len(index['clips'])} clips: {found}. {again} questions "
                  "are asked a second time.", "",
                  *tables.table(["Quantity", *columns], [[row, *(c[i] for c in columns.values())]
                                                         for i, row in enumerate(rows(edges))]),
                  "### Drawbacks, as measured", "", *(f"- {line}" for line in said), ""]
    lines += ["## Drawbacks that are not numbers", "", *(f"- {KNOWN[b]}" for b in KNOWN if b in used), ""]
    return "\n".join(lines)


def run(path, out, judge=None, task=None, most=None):
    """Asks one judge, if one is named, and writes the report of all judges. Returns the report's path."""
    config, folder = configs.read(path), out / path.stem
    if judge is not None and judge not in config["judges"]:
        raise SystemExit(f"{path.name} has no judge {judge}. It has {', '.join(config['judges'])}")
    names = config["check"]["tasks"] if task is None else [task]
    loaded = {name: load(config, folder / "pairs" / name, name) for name in names}
    if judge is not None and config["judges"][judge]["backend"] != "simulated":
        try:
            ask(path, config, folder, judge, loaded, most)
        except backends.Unavailable as error:
            raise SystemExit(str(error)) from None
    written = folder / "report.md"
    written.write_text(report(config, folder, loaded))
    return written
