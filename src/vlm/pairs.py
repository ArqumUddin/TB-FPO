"""The fixed pairs of the offline check of a judge (Section 7.1), made from the policies that finished runs kept.

They are chosen once, with a seed, and kept on disk with their strips, so that every judge sees the same pairs."""

import functools
import json
import math
import types
import typing

import jax
import numpy as np
import yaml
from PIL import Image
from scipy.spatial.distance import pdist

from src.behavior import evaluation, features, measure
from src.experiments import configs, setup, trials
from src.learners import fpopp
from src.method import rounds
from src.method.judge import Clip, utility
from src.tasks import tasks
from src.vlm import judge_check, strips


class Candidate(typing.NamedTuple):
    """One label of a policy that a finished run kept, with the return J and the z that its run measured."""
    study: str
    run: str
    policy: str
    label: int
    level: int | None
    J: float
    z: list

    @property
    def name(self):
        return f"{self.study}-{self.run}-{self.policy.removesuffix('.pkl')}-{self.label}"


def settings(config, files, task):
    """All that decides which pairs a task gets and what is in them, as it is kept beside them."""
    census = files.census
    return json.loads(json.dumps({
        "pairs": config["pairs"], "edges": config["check"]["distance_edges"],
        "per_bin": judge_check.number(config["check"]["pairs_per_bin"]), "strip": config["strips"][task],
        "utility": setup.preference(files.config, task), "delta": census["delta"][task],
        "measurement": {name: census[name] for name in ("start_seed", "episodes")},
        "episodes": files.config["rule"]["N_eval"]}))


def _labels(entry):
    """The policy file of a round of the log, or of the end, and its labels with their return, z and spread."""
    if "round" in entry:
        return f"policy_{entry['round']:03}.pkl", enumerate(zip(entry["J"], entry["z"], entry["spread"]))
    return "policy.pkl", [(entry["favorite"], (entry["J"], entry["z"], entry["spread"]))]


def candidates(runs, studies, task, files, band):
    """Every label that a finished run of the task kept, with a behavior and a return at most `band` epsilon below the
    top return of the census, as its run measured them. The judge is only asked about labels that tie."""
    found = []
    for study in studies:
        for done in sorted((runs / study).glob("*/result.json")):
            folder = done.parent
            job = yaml.safe_load((folder / "config.yaml").read_text())["job"]
            if job["task"] != task:
                continue
            top = setup.reference(files, task, job["level"])
            floor = top - band * files.census["tolerance"] * abs(top)
            for entry in [*trials.read_log(folder), json.loads(done.read_text())]:
                policy, labels = _labels(entry)
                found += [Candidate(study, folder.name, policy, k, job["level"], float(J), z)
                          for k, (J, z, spread) in labels
                          if math.isfinite(spread) and J >= floor and (folder / policy).exists()]
    return found


def apart(z, delta):
    """D in units of delta between every two rows of z, with the rows."""
    z = np.asarray(z, float)
    first, second = np.triu_indices(len(z), 1)
    return first, second, pdist(z) / np.sqrt(z.shape[1]) / delta


def preselect(found, delta, edges, per_bin, size, rng):
    """At most `size` candidates, by the z that the runs measured: first those of `per_bin` pairs in every distance
    range, the rarest range first, and then others at random. Every pair of them can be picked later."""
    first, second, D = apart([c.z for c in found], delta)
    inside = [np.flatnonzero((D >= low) & (D < high)) for low, high in judge_check.ranges([], edges)]
    chosen = set()
    for members in sorted(inside, key=len):
        for i in rng.permutation(members)[:per_bin]:
            if len(chosen | {first[i], second[i]}) <= size:
                chosen |= {first[i], second[i]}
    rest = [i for i in rng.permutation(len(found)) if i not in chosen]
    return [found[i] for i in sorted([*chosen, *rest[: max(size - len(chosen), 0)]])]


def pick(clips, delta, edges, per_bin, min_gap, rng):
    """`per_bin` pairs in every distance range by the z measured now, with utilities at least `min_gap` apart.
    Which clip of a pair comes first is drawn too. A range that has fewer pairs gets all it has."""
    first, second, D = apart([c["z"] for c in clips], delta)
    u = np.array([c["utility"] for c in clips])
    differ, chosen = np.abs(u[first] - u[second]) >= min_gap, []
    for low, high in judge_check.ranges([], edges):
        for i in rng.permutation(np.flatnonzero(differ & (D >= low) & (D < high)))[:per_bin]:
            a, b = (first[i], second[i]) if rng.random() < 0.5 else (second[i], first[i])
            chosen.append({"first": int(a), "second": int(b), "distance": float(D[i]), "range": [low, high]})
    return chosen


def clipper(files, task, level, about, strip, key):
    """setup.prepare's clip for a kept policy: the hidden utility as the census measures it, and the strip of the
    episode of median return out of N_eval, all of them from the start states of `key`."""
    env = tasks.load(task, level)
    config = fpopp.config_from_dict(about["learner"], {"labels": about["settings"]["K"],
                                                       "label_dim": about["label_dim"]})
    scale, settle, cell = files.scales[task], files.settle[task], files.plan["tasks"][task]
    liked = setup.preference(files.config, task)
    evaluate = rounds.evaluator(features.TASKS[task], env, config, scale, settle, strips.pose)
    make_act = lambda env, params: fpopp.policy(*params[:2], config, env, label=params[2])
    qualities = measure.measurer(task, env, make_act, config.episode_length, files.census, scale,
                                 evaluation.Push(**cell["push"]) if "push" in cell else None, settle)
    hidden_key = jax.random.PRNGKey(files.census["start_seed"])
    graded = {term["quantity"] for term in liked if "quantity" in term}

    def clip(policy, k):
        state = types.SimpleNamespace(params={part: policy["params"][part] for part in ("policy", "policy_label")},
                                      normalizer=policy["normalizer"])
        measured = evaluate(state, key, files.config["rule"]["N_eval"], [k])
        hidden = qualities((state.params, state.normalizer, k), hidden_key, graded)
        return Clip(utility(hidden, liked), strips.of_label(env.mj_model, *measured.episodes[0], strip), hidden), env.dt
    return clip


def measured(chosen, folder, files, task, strip, key, runs):
    """Measures and draws every chosen candidate that has no file in the folder yet. Returns what is kept of all."""
    (folder / "clips").mkdir(parents=True, exist_ok=True)

    @functools.cache
    def compiled(level, network):
        return clipper(files, task, level, yaml.safe_load(network), strip, key)

    kept = []
    for n, c in enumerate(chosen):
        path, run = folder / "clips" / f"{c.name}.json", runs / c.study / c.run
        if not path.exists():
            about = yaml.safe_load((run / "config.yaml").read_text())
            network = yaml.safe_dump({"learner": about["learner"], "settings": {"K": about["settings"]["K"]},
                                      "label_dim": about["label_dim"]})
            clip, dt = compiled(c.level, network)(rounds.load(run / c.policy), c.label)
            Image.fromarray(clip.strip).save(folder / "clips" / f"{c.name}.png")
            entry = {"study": c.study, "run": c.run, "policy": c.policy, "label": c.label, "level": c.level,
                     "logged": {"J": c.J, "z": c.z}, "utility": clip.utility, "return": clip.measured["return"],
                     "z": clip.measured["z"], "spread": clip.measured["spread"], "measured": clip.measured,
                     "strip": f"clips/{c.name}.png", "dt": dt}
            rounds.write(path, json.dumps(entry, indent=1).encode())
            print(f"{task}: clip {n + 1} of {len(chosen)}, utility {clip.utility:.3f}", flush=True)
        kept.append(json.loads(path.read_text()))
    return kept


def build(path, task, folder, runs):
    """Chooses, measures, draws and keeps the pairs of one task in `folder`, from the config at `path`. An interrupted
    build goes on where it stopped. Kept pairs are returned as they are, and are refused if made with other settings."""
    config = configs.read(path)
    files = setup.read(path.parent / config["pairs"]["rounds"])
    wanted, index, choice = settings(config, files, task), folder / "pairs.json", folder / "preselected.json"
    for made in (index, choice):
        if made.exists() and json.loads(made.read_text())["settings"] != wanted:
            raise ValueError(f"the pairs in {folder} were made with other settings. Move them away to make new ones")
    if index.exists():
        return json.loads(index.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    asked, delta, edges = wanted["pairs"], wanted["delta"], wanted["edges"]
    preselecting, picking = map(np.random.default_rng, np.random.SeedSequence(asked["seed"]).spawn(2))
    if not choice.exists():
        found = candidates(runs, asked["studies"], task, files, asked["return_band"])
        if len(found) < 2:
            raise ValueError(f"the finished runs of {', '.join(asked['studies'])} hold too few policies of {task}")
        chosen = preselect(found, delta, edges, wanted["per_bin"], asked["clips"], preselecting)
        rounds.write(choice, json.dumps({"settings": wanted, "candidates": len(found),
                                         "chosen": [c._asdict() for c in chosen]}, indent=1).encode())
    preselected = json.loads(choice.read_text())
    clips = measured([Candidate(**c) for c in preselected["chosen"]], folder, files, task, wanted["strip"],
                     jax.random.PRNGKey(asked["seed"]), runs)
    clips = [c for c in clips if math.isfinite(c["spread"])]
    chosen = pick(clips, delta, edges, wanted["per_bin"], asked["min_gap"], picking)
    made = {"settings": wanted, "task": task, "dt": clips[0]["dt"], "candidates": preselected["candidates"],
            "clips": clips, "pairs": chosen,
            "ranges": [{"from": low, "to": high, "wanted": wanted["per_bin"],
                        "found": sum(p["range"] == [low, high] for p in chosen)}
                       for low, high in judge_check.ranges([], edges)]}
    rounds.write(index, json.dumps(made, indent=1).encode())
    return made


def load(folder):
    """The kept pairs of a task as the check takes them, and all that is kept about them."""
    index = json.loads((folder / "pairs.json").read_text())
    shown = [Clip(c["utility"], np.asarray(Image.open(folder / c["strip"]).convert("RGB")), c["measured"])
             for c in index["clips"]]
    return index, [judge_check.Pair(shown[p["first"]], shown[p["second"]], p["distance"]) for p in index["pairs"]]
