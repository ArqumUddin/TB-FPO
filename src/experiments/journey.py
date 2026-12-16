"""The point mass's story as a page you watch: the labels of a method run find both routes around the pillar, round by
round, and the judge steers them to the one away from the fragile item, while plain learners keep the route they found
first. One HTML file that works offline, with its data inside."""

import datetime
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from src import rewards
from src.experiments import control_runs, experiment, tie_census, trials
from src.experiments.runlog import REPO
from src.method import schedule
from src.tasks import scenes

TEMPLATE = Path(__file__).with_name("journey.html")
PLACEHOLDER = "__JOURNEY_DATA__"
STUDY = REPO / "configs" / "short_controls.yaml"
LEARNERS, JUDGED = "short_journey_learners", "short_vlm"
CELL = ("point_mass", None)
PLAIN = {"fpopp": "FPO++", "fpo": "FPO", "ppo": "PPO"}
JUDGES = {"opus": "Claude Opus", "sonnet": "Claude Sonnet", "haiku": "Claude Haiku", "qwen": "local Qwen"}
GRID = 60
SAID = {"over": "over the top, away from the red item", "under": "past the red item"}
CHOICE = {"over": "away from the red item", "under": "past the red item"}


def tidy(x):
    """Plain JSON with four significant digits. What is not a finite number becomes None."""
    if isinstance(x, dict):
        return {str(k): tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [tidy(v) for v in x]
    if x is None or isinstance(x, (str, bool, np.bool_)):
        return bool(x) if isinstance(x, np.bool_) else x
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    return float(f"{x:.4g}") if math.isfinite(x) else None


def arena():
    """The point mass's scene from above, in metres: from its model, its reward and its reset."""
    model = mujoco.MjModel.from_xml_path(str(scenes.ASSETS / "point_mass.xml"))
    disc = lambda name: [*model.geom(name).pos[:2], model.geom(name).size[0]]
    return {"floor": model.geom("ground").size[:2], "reach": [model.joint("x").range, model.joint("y").range],
            "pillar": disc("pillar"), "item": disc("fragile"), "goal": [*rewards.POINT_MASS_GOAL,
                                                                     model.geom("goal").size[0]],
            "start": scenes.POINT_MASS_START_X, "ball": model.geom("mass").size[0]}


def path(z, scales, spread=0.0):
    """Where the point mass was on average at the instants of its feature, in metres, after the middle of where it
    starts. z is psi over scales, and psi holds the positions, so z times scales gives them back. None for a policy
    without one behavior."""
    if z is None or spread is None or not math.isfinite(spread):
        return None
    return np.vstack([[np.mean(scenes.POINT_MASS_START_X), 0.0], (np.asarray(z, float) * scales).reshape(-1, 2)])


def route(points, scene):
    """The way a path goes around the pillar: "over" the top, away from the fragile item, or "under" it, past the item.
    None if it does not get past the pillar, or if it runs through it, as a mean of episodes that split does. The side
    is that of the instant closest to the pillar."""
    center, size = np.asarray(scene["pillar"][:2]), scene["pillar"][2]
    if points is None or points[:, 0].max() < center[0] + size:
        return None
    near = points[np.argmin(np.linalg.norm(points - center, axis=1))]
    if np.linalg.norm(near - center) < size:
        return None
    return "under" if (near[1] - center[1]) * (scene["item"][1] - center[1]) > 0 else "over"


def where(z, scales, scene, spread=0.0):
    points = path(z, scales, spread)
    return points, route(points, scene)


def progress(curve, total):
    """A curve as rows of the share of training and the return."""
    return [[p["steps"] / total, p["return"]] for p in curve]


def median(curves):
    """The median return over seeds at GRID even places of training. A seed that has ended keeps its last return."""
    curves = [np.asarray(c, float) for c in curves if len(c)]
    if not curves:
        return []
    return [[x, float(np.median([np.interp(x, c[:, 0], c[:, 1]) for c in curves]))] for x in np.linspace(0, 1, GRID)]


def verdict(entry, routes, M):
    """What the judge said in a round: the route of the favorite it leaves, how many of M answers went to that one, and
    the route of the favorite before. None without a verdict."""
    votes = {int(j): v for j, v in entry["votes"].items() if v is not None}
    if not votes:
        return None
    k, switched = trials.chosen(entry), entry["installed"] is not None and entry["by"] == "judge"
    return {"route": routes[k], "from": routes[entry["favorite"]], "switched": switched, "of": M,
            "votes": votes[k] if switched else M - max(votes.values())}


def sides(routes):
    """Where the labels go, in words."""
    over, under, K = routes.count("over"), routes.count("under"), len(routes)
    if over and under:
        return f"{over} of {K} labels go over the top, {under} past the red item."
    return count(routes, "over" if over else "under")


def count(routes, way):
    n, K = routes.count(way), len(routes)
    return f"{f'All {K}' if n == K else f'{n} of {K}'} labels now {'goes' if n == 1 else 'go'} {SAID[way]}."


def kept(judge, M):
    """A verdict that leaves the favorite where it is, in words."""
    if judge["votes"] > M / 2:
        return f"The judge compares the favorite with a rival that earns the same, and keeps it, {judge['votes']} of {M}."
    return (f"The judge compares the favorite with a rival that earns the same and is split, {judge['votes']} of {M}, "
            "so the favorite stays.")


def story(trial, rounds, final):
    """What happens in a method run, in plain words. A beat comes when the labels first find a way around the pillar,
    when the push first spreads them over both routes, at every switch, when the judge first speaks after one, when a
    low grade opens the search or confidence closes it, and when it stops. All but the judge's repeats are key."""
    s, log, result = trial.settings, trial.log, trial.outcome["result"]
    K, M, y_stop, push = s["K"], s["M"], s["y_stop"], s.get("push", True)
    both, grow, shrink = ("the push and the search radius", "grow", "shrink") if push else (
        "the search radius", "grows", "shrinks")
    if not rounds:
        return []
    beats = [{"at": 0.0, "key": True, "text": f"Training starts. The {K} labels begin alike"
              + (", and none gets around the pillar yet." if not any(rounds[0]["routes"]) else ".")}]
    found = spread = switched = False
    last, said = None, {}
    for i, (e, r) in enumerate(zip(log, rounds)):
        now, new, old, judge, before = r["routes"], e["installed"], e["favorite"], r["judge"], log[max(i - 1, 0)]
        ring = "" if switched else " (the ringed ball)"
        kind = text = None
        if new is not None and e["by"] == "judge":
            kind = "verdict"
            if now[new] and now[old] and now[new] != now[old]:
                text = (f"Both routes earn about the same return, so the judge is asked. It prefers the one "
                        f"{CHOICE[now[new]]}, {judge['votes']} of {M}.")
            else:
                text = (f"Two labels earn about the same return, so the judge is asked. It prefers the challenger, "
                        f"{judge['votes']} of {M}.")
        elif new is not None:
            kind = "return"
            if now[new] and not found:
                text = (f"One label finds a way around the pillar, {SAID[now[new]]}. It earns more, so it becomes the "
                        f"favorite{ring}.")
            else:
                text = f"A label earns more, so it becomes the favorite{ring}" + (
                    f". It goes {SAID[now[new]]}." if now[new] else ".")
        elif any(now) and not found:
            kind, text = "found", "The labels find a way around the pillar. " + sides(now)
        elif push and not spread and {"over", "under"} <= set(now):
            kind, text = "spread", f"The push spreads the {K} labels onto both sides of the pillar."
            text += f" {kept(judge, M)}" if judge else ""
        elif judge and last not in ("verdict", "kept"):
            kind, text = "kept", kept(judge, M)
        elif e["x"] > before["x"] and e.get("y") is not None and e["y"] < y_stop and said.get("low") != old:
            kind = "low"
            text = ("The judge rates the favorite low" + (", as it passes the red item" if now[old] == "under" else "")
                    + f", so {both} {grow}.")
        elif e["x"] < before["x"] and e["c"] > before["c"] and found and said.get("calm") != old:
            kind = "calm"
            text = f"Confidence grows, so {both} {shrink}." + (f" {count(now, now[old])}" if now[old] else "")
        found, switched = found or any(now), switched or new is not None
        spread = spread or kind in ("spread", "verdict", "kept")
        if kind:
            beats.append({"at": r["at"], "key": kind != "kept", "text": text})
            last, said[kind] = "kept" if kind == "spread" and judge else kind, old
    beats.append({"at": rounds[-1]["at"] + 0.15 * (1 - rounds[-1]["at"]), "key": True, "text": (
        f"The search stops: {trials.STOPS.get(result['stop'], result['stop'])}. The favorite trains on alone and ends "
        f"{SAID.get(final, 'with no single route')}.")})
    return beats


def method_seed(trial, end, scene):
    """One finished method run: where every label went in every round, what the judge said, the schedule, its return
    over training, its final policy and its story. Shares of training are of all its steps, the closing stage's too."""
    s, log, result = trial.settings, trial.log, trial.outcome["result"]
    scales = np.array(yaml.safe_load((trial.folder / "config.yaml").read_text())["scales"])
    total, beta_max = result["steps"], s["e_max"] / schedule.reach(s["K"], s.get("crowd", "sum"))
    rounds = []
    for e in log:
        places = [where(z, scales, scene, spread) for z, spread in zip(e["z"], e["spread"])]
        routes = [r for _, r in places]
        rounds.append({"at": e["steps"] / total, "steps": e["steps"], "favorite": trials.chosen(e),
                       "paths": [p for p, _ in places], "routes": routes, "c": e["c"], "push": e["beta"] / beta_max,
                       "radius": e["rho"] / s["rho_max"], "judge": verdict(e, routes, s["M"])})
    points, final = where(result["z"], scales, scene, result["spread"])
    return {"seed": trial.job.seed, "steps": total, "curve": progress(trials.curve(trial), total), "rounds": rounds,
            "path": points, "route": final, "wanted": end.get("wanted"), "below": end.get("below"),
            "story": story(trial, rounds, final)}


def chosen_seed(seeds):
    """The seed shown first: the first in which the judge moved the favorite from the route past the fragile item to
    the one away from it, or else the first."""
    return next((i for i, seed in enumerate(seeds) for r in seed["rounds"]
                 if r["judge"] and r["judge"]["switched"] and (r["judge"]["from"], r["judge"]["route"]) == (
                     "under", "over")), 0)


def method_lane(title, about, group, found, ends, scene):
    """A lane of method runs, by seed. `ends` has what the report of the controls counts of each."""
    seeds = [method_seed(t, ends.get(t.job.seed, {}), scene) for t in sorted(found, key=lambda t: t.job.seed)]
    return {"title": title, "about": about, "kind": "method", "group": group, "seeds": seeds,
            "default": chosen_seed(seeds), "c_stop": found[0].settings["c_stop"]}


def plain_seed(job, folder, scales, scene, end):
    """One finished run of a plain learner: its return over training, where it ended and, if its result has them, where
    it went at every evaluation on the way. The end is its measure.json or else its last snapshot."""
    last, result = measured(folder)
    snapshots = result.get("snapshots") or []
    curve = result.get("curve") or snapshots
    total = curve[-1]["steps"] if curve and curve[-1]["steps"] else 1
    points, final = where(last.get("z"), scales, scene, last.get("spread", 0.0))
    return {"seed": job.seed, "steps": total, "curve": progress(curve, total), "path": points, "route": final,
            "wanted": end.get("wanted"), "below": end.get("below"),
            "snapshots": [{"at": snap["steps"] / total, "steps": snap["steps"],
                           **dict(zip(("path", "route"), where(snap["z"], scales, scene, snap.get("spread", 0.0))))}
                          for snap in snapshots]}


def measured(folder):
    """What was measured of a plain learner's final policy, from its measure.json or else its last snapshot, and its
    result."""
    result, path = json.loads((folder / "result.json").read_text()), folder / "measure.json"
    snapshots = result.get("snapshots") or [{}]
    return (json.loads(path.read_text()) if path.exists() else snapshots[-1]), result


def finished(folder):
    """The finished plain runs on the point mass in `folder`, by learner and seed. The latest run of a seed counts."""
    found = {}
    for path in sorted(Path(folder).glob("*/result.json")):
        job = experiment.Job(**json.loads(path.read_text())["job"])
        if job[:2] == CELL and job.learner in PLAIN:
            found.setdefault(job.learner, {})[job.seed] = path.parent
    return found


def plain_lanes(study, data, runs, scene):
    """A lane for every plain learner: from the runs that recorded their way when it has any, else from the census."""
    scales, band = study.files.scales[CELL[0]], control_runs.band_of(study, CELL)
    policies = study.runs.parent / Path(study.files.config["policies"]).stem
    census = {}
    for job, folder in tie_census.counted(study.files.census, policies).items():
        if job[:2] == CELL and job.learner in PLAIN:
            census.setdefault(job.learner, {})[job.seed] = folder
    recorded, lanes = finished(runs / LEARNERS), []
    for learner, name in PLAIN.items():
        folders = recorded.get(learner) or census.get(learner)
        if not folders:
            continue
        if learner in recorded:
            ends = {seed: control_runs.baseline(study.files, experiment.Job(*CELL, learner, seed), measured(folder)[0],
                                                band, data.y_stop) for seed, folder in folders.items()}
        else:
            runs_of = data.runs.get((CELL, name))
            ends = {end["seed"]: end for end in (runs_of.ends if runs_of else [])}
        seeds = [plain_seed(experiment.Job(*CELL, learner, seed), folder, scales, scene, ends.get(seed, {}))
                 for seed, folder in sorted(folders.items())]
        lanes.append({"title": name, "about": "plain learner", "kind": "plain", "group": "plain", "seeds": seeds,
                      "median": median([s["curve"] for s in seeds])})
    return lanes


def judge_of(about):
    """The judge of a run, from its config: the one its arm names, else a `judge` that names one, else the arm."""
    for named in ((about.get("arm") or {}).get("judge"), about.get("judge")):
        named = (named.get("name") or named.get("model")) if isinstance(named, dict) else named
        if isinstance(named, str) and named:
            return named
    return about["job"]["learner"]


def judged(folder):
    """The finished method runs on the point mass that real judges took part in, by the name of the judge."""
    found = {}
    for path in sorted(Path(folder).glob("*/config.yaml")):
        run, about = path.parent, yaml.safe_load(path.read_text())
        job = experiment.Job(**about["job"])
        if job[:2] == CELL and (run / "outcome.json").exists():
            trial = trials.Trial(job, run, json.loads((run / "settings.json").read_text()), trials.read_log(run),
                                 json.loads((run / "outcome.json").read_text()), [])
            found.setdefault(judge_of(about), {})[job.seed] = trial
    return found


def shown(name):
    return next((said for part, said in JUDGES.items() if part in name.lower()), name)


def method_lanes(study, data, found, runs, scene):
    """The method with the simulated judge, with every real judge that has finished runs, and the two controls."""
    p = lambda arm: trials.files_of(study, arm).config["p"]
    arms = {control_runs.METHOD: ("method", lambda: f"with the simulated judge ({p(control_runs.METHOD):.0%} right)"),
            "no push": ("control", lambda: "TB-FPO without the push"),
            "coin": ("control", lambda: f"TB-FPO with a judge that guesses ({p('coin'):.0%} right)")}
    lanes = {}
    for arm, (group, about) in arms.items():
        mine = [t for t in found if t.outcome and t.job[:3] == (*CELL, arm)]
        if mine:
            runs_of = data.runs[CELL, arm]
            lanes[arm] = method_lane(control_runs.METHOD if group == "method" else arm, about(), group, mine,
                                     {end["seed"]: end for end in runs_of.ends}, scene)
    lanes.get(control_runs.METHOD, {})["story"] = True
    band, order = control_runs.band_of(study, CELL), list(JUDGES.values())
    real = sorted(judged(runs / JUDGED).items(),
                  key=lambda item: (order.index(shown(item[0])) if shown(item[0]) in order else len(order), item[0]))
    judges = [method_lane(control_runs.METHOD, f"with {shown(name)}", "method", list(seeds.values()),
                          {seed: control_runs.finished(t, band, data.y_stop) for seed, t in seeds.items()}, scene)
              for name, seeds in real]
    return [*([lanes[control_runs.METHOD]] if control_runs.METHOD in lanes else []), *judges], [
        lanes[arm] for arm in ("no push", "coin") if arm in lanes]


def tally(lane):
    """How many of a lane's runs took the wanted route, of those for which that is known."""
    told = [s["wanted"] for s in lane["seeds"] if s["wanted"] is not None]
    return {**lane, "found": sum(told), "known": len(told)}


def build(study, found, runs=REPO / "runs"):
    """Everything the page shows, as plain JSON."""
    runs, data, scene = Path(runs), control_runs.gather(study, found), arena()
    method, controls = method_lanes(study, data, found, runs, scene)
    lanes = [tally(lane) for lane in (*method, *plain_lanes(study, data, runs, scene), *controls)]
    top = max((r for lane in lanes for s in lane["seeds"] for _, r in s["curve"]), default=1.0)
    return tidy({"made": datetime.date.today().isoformat(), "study": study.name, "arena": scene, "top": top,
                 "lanes": lanes})


def page(data):
    """The HTML of the page with `data` in it. No text in the data can end the script that holds it."""
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.read_text().replace(PLACEHOLDER, text)


def write(out, config=STUDY, runs=REPO / "runs"):
    """Writes the page from the runs there are and returns its path."""
    study = trials.read(config, runs)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(build(study, trials.collect(study), Path(runs))))
    return out
