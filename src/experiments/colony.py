"""A run of the method as an ant colony, to watch while it trains: every label is an ant on a map of what it does, as
big as its share of the robots, with a fading trail of where it was. Pruned labels die where they stood, the favorite
is the queen inside its trust region, and the judge's questions flash up with the strips it was shown. `serve` shows a
run live in the browser, `write` keeps one as a single page that works offline. A folder of runs, a study, gets an
index of all of them, each linked to its own colony: `serve_study` live, `write_study` as a folder of pages. Nothing
here imports JAX, so watching never touches the GPU that the run trains on."""

import base64
import hashlib
import http.server
import json
import math
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import yaml

TEMPLATE = Path(__file__).with_name("colony.html")
PLACEHOLDER, POLL_PLACEHOLDER = "__COLONY_DATA__", "__COLONY_POLL__"
SCENE = Path(__file__).parents[1] / "tasks" / "assets" / "point_mass.xml"
ARCHIVE = "judge"
START = (-0.7, -0.5)
WALKER = {"torso height": 0, "torso tilt": 2, "speed": 3, "right foot's height's variation": 6,
          "left foot's height's variation": 7, "right foot on the ground": 8, "left foot on the ground": 9,
          "right foot ahead": 11}
ASIDE = {"behind", "mixed"}
JUDGES = {"opus": "Claude Opus", "sonnet": "Claude Sonnet", "haiku": "Claude Haiku", "qwen": "local Qwen",
          "gemma": "local Gemma"}
TASKS = {"walker": "Walker", "point_mass": "Point mass", "quadruped": "Quadruped", "push_t": "Push-T",
         "xarm_reach": "Arm"}
STOPS = {"confident": "confident in a favorite with good grades", "budget": "the judge's budget is spent",
         "simulation budget": "the simulation budget is spent", "judged": "the judge has chosen among all labels"}
UPRIGHT, CRAWLING, EVEN = 1.0, 0.45, 0.15
WAYS = {"over": "over the top", "under": "past the red item"}
DEEP = 4
WHY = {"duplicate": "it did what a label that earns more does", "outside": "it was outside the trust region",
       "return": "it earned the least"}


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


def finite(x):
    return x is not None and bool(np.isfinite(np.asarray(x, float)).all())


def gait(z, scales):
    """What a walker's z says of its gait, in the units of measure.py: torso height (m), tilt (degrees), speed (m/s)
    and the limp of quality.limp, 0 for an even gait. Its gaps in duty and in lead are those of quality.limp, from the
    means of the feature. The gap in lift is a stand-in: z has no peak lift per stride, so the feet's height variation
    takes its place in the same share, |right - left| / the larger."""
    psi = np.asarray(z, float) * np.asarray(scales, float)
    right, left = psi[WALKER["right foot's height's variation"]], psi[WALKER["left foot's height's variation"]]
    higher = max(right, left)
    share = abs(right - left) / higher if higher > 0 else 0.0
    duty = abs(psi[WALKER["right foot on the ground"]] - psi[WALKER["left foot on the ground"]])
    lead = abs(psi[WALKER["right foot ahead"]])
    return {"torso_height": float(psi[WALKER["torso height"]]), "torso_tilt": math.degrees(psi[WALKER["torso tilt"]]),
            "speed": float(psi[WALKER["speed"]]), "limp": float((duty + share + lead) / 3)}


def words(found):
    """A gait in two plain words: how high the torso is and how even the strides are."""
    h = found["torso_height"]
    height = "upright" if h >= UPRIGHT else "crawling" if h < CRAWLING else "crouched"
    return f"{height}, {'even strides' if found['limp'] < EVEN else 'limping'}"


def reach(f, z, rho):
    """How far the number f(z) can move while z moves by at most rho in the distance D of the feature space, to first
    order: rho times the root of d times the length of f's gradient. A kink counts with its steeper side."""
    z = np.asarray(z, float)
    base, h = f(z), 1e-4
    rates = [max(abs(f(z + h * e) - base), abs(f(z - h * e) - base)) / h for e in np.eye(len(z))]
    return rho * math.sqrt(len(z)) * float(np.linalg.norm(rates))


def arena():
    """The point mass's scene from above, in metres, from its model file. The start is scenes.POINT_MASS_START_X."""
    geoms = {g.get("name"): g for g in ElementTree.parse(SCENE).iter("geom")}
    joints = {j.get("name"): j for j in ElementTree.parse(SCENE).iter("joint")}
    numbers = lambda text: [float(v) for v in text.split()]
    disc = lambda name: [*numbers(geoms[name].get("pos", "0 0 0"))[:2], numbers(geoms[name].get("size"))[0]]
    return {"floor": numbers(geoms["ground"].get("size"))[:2], "reach": [numbers(joints[n].get("range")) for n in "xy"],
            "pillar": disc("pillar"), "item": disc("fragile"), "goal": disc("goal"), "start": list(START),
            "ball": numbers(geoms["mass"].get("size"))[0]}


def path(z, scales):
    """Where the point mass was at the 8 instants of its feature, after the middle of where it starts: z times the
    scales gives the positions back."""
    return np.vstack([[np.mean(START), 0.0], (np.asarray(z, float) * np.asarray(scales, float)).reshape(-1, 2)])


def midpoint(points):
    """The place halfway along a path, by its length."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total = steps.sum()
    if total <= 0:
        return np.asarray(points[0], float)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    i = min(int(np.searchsorted(along, total / 2, side="right")) - 1, len(steps) - 1)
    share = (total / 2 - along[i]) / steps[i] if steps[i] > 0 else 0.0
    return points[i] + share * (points[i + 1] - points[i])


def route(points, scene):
    """The way a path goes around the pillar, as journey.route says it: "over" the top, away from the fragile item, or
    "under" it, past the item. None if it does not get past the pillar or runs through it."""
    center, size = np.asarray(scene["pillar"][:2]), scene["pillar"][2]
    if points is None or points[:, 0].max() < center[0] + size:
        return None
    near = points[np.argmin(np.linalg.norm(points - center, axis=1))]
    if np.linalg.norm(near - center) < size:
        return None
    return "under" if (near[1] - center[1]) * (scene["item"][1] - center[1]) > 0 else "over"


class Walker:
    """Across: torso height. Up: how even the strides are, 1 minus the limp. A limp that the run measured and logged
    takes the place of the one from z."""

    kind = "walker"

    def __init__(self, scales):
        self.scales = scales

    def place(self, z, limp=None):
        found = gait(z, self.scales)
        limp = found["limp"] if limp is None or not finite(limp) else limp
        return [found["torso_height"], min(max(1 - limp, 0.0), 1.0)], {}

    def trust(self, z, rho):
        return [reach(lambda z: self.place(z)[0][axis], z, rho) for axis in (0, 1)]

    def frame(self, places):
        low, high = (min([0.0, *places[:, 0]]), max([1.4, *places[:, 0]])) if len(places) else (0.0, 1.4)
        return {"x": {"name": "torso height", "unit": "m", "domain": [math.floor(low * 10) / 10,
                                                                       math.ceil(high * 10) / 10]},
                "y": {"name": "gait evenness", "unit": "", "domain": [0, 1]},
                "corners": [{"at": "tr", "text": "upright, even strides: what was asked for", "wanted": True},
                            {"at": "tl", "text": "crawling, even strides"},
                            {"at": "bl", "text": "crawling, limping"},
                            {"at": "br", "text": "upright, limping"}]}

    def end(self, z):
        found = gait(z, self.scales)
        return {"gait": found, "words": words(found), "route": None}


class Arena:
    """The point mass's arena from above. An ant stands halfway along its label's path."""

    kind = "arena"

    def __init__(self, scales):
        self.scales, self.scene = scales, arena()
        x, y = np.reshape(scales, (-1, 2)).T
        self.per = [math.sqrt(len(scales)) / math.sqrt((1 / x**2).sum()), math.sqrt(len(scales)) / math.sqrt(
            (1 / y**2).sum())]

    def place(self, z, limp=None):
        points = path(z, self.scales)
        return midpoint(points).tolist(), {"path": points.tolist()}

    def trust(self, z, rho):
        return [rho * self.per[0], rho * self.per[1]]

    def frame(self, places):
        (fx, fy) = self.scene["floor"]
        return {"arena": self.scene, "x": {"domain": [-fx, fx]}, "y": {"domain": [-fy, fy]},
                "corners": [{"at": "top", "text": "over the top: what was asked for", "wanted": True},
                            {"at": "bottom", "text": "past the red item"}]}

    def end(self, z):
        way = route(path(z, self.scales), self.scene)
        said = {"over": "over the top, away from the red item", "under": "past the red item"}
        return {"gait": None, "words": said.get(way, "no single way around the pillar"), "route": way}


class Plane:
    """For a task without a map of its own: the two directions in which the labels differ most (animation.plane).
    Distances on it are never more than D."""

    kind = "plane"

    def __init__(self, log, result):
        rows = [e["z"][row] for e in log for row in range(len(e["z"]))
                if _living(e, row) and finite(_at(e, "spread", row)) and finite(e["z"][row])]
        rows += [result["z"]] if result and finite(result.get("spread")) else []
        z = np.array(rows, float)
        d = z.shape[1] if len(rows) else 1
        self.center = z.mean(axis=0) if len(rows) else np.zeros(d)
        _, _, axes = np.linalg.svd(np.vstack([z - self.center, np.zeros(d)]) if len(rows) else np.zeros((1, d)))
        self.axes = np.vstack([axes, np.zeros((2, d))])[:2]

    def place(self, z, limp=None):
        return ((np.asarray(z, float) - self.center) @ self.axes.T / math.sqrt(len(self.center))).tolist(), {}

    def trust(self, z, rho):
        return [rho, rho]

    def frame(self, places):
        low, high = (places.min(axis=0), places.max(axis=0)) if len(places) else (np.zeros(2), np.ones(2))
        middle, half = (low + high) / 2, max((high - low).max() / 2, 0.5) * 1.15
        return {"x": {"name": "the direction in which the labels differ most", "domain": [middle[0] - half,
                                                                                          middle[0] + half]},
                "y": {"name": "the next", "domain": [middle[1] - half, middle[1] + half]}, "corners": []}

    def end(self, z):
        return {"gait": None, "words": None, "route": None}


def chart(task, scales, log, result):
    if task == "walker" and len(scales) == 12:
        return Walker(scales)
    if task == "point_mass" and len(scales) == 16:
        return Arena(scales)
    return Plane(log, result)


def read_log(path):
    """Every round that was written to its end. A line that is still being written is left for the next look, and one
    that does not parse is passed over."""
    found = []
    for line in path.read_text().splitlines(keepends=True) if path.exists() else []:
        if line.endswith("\n") and line.strip():
            try:
                found.append(json.loads(line))
            except ValueError:
                pass
    return found


def last_round(path):
    """The last round of a log that was written to its end, without parsing the others, or None."""
    try:
        text = path.read_bytes()
    except FileNotFoundError:
        return None
    for line in reversed(text.split(b"\n")[:-1]):
        if line.strip():
            try:
                return json.loads(line)
            except ValueError:
                pass
    return None


def loaded(path):
    """The JSON in `path`, or None while it is not there or not whole."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return None


_KEPT = {}


def archive(folder):
    """The judge's questions of a run by their number, with what it was shown and what it answered."""
    found = {}
    for path in sorted(folder.glob("[0-9]*.json")) if folder.is_dir() else []:
        stamp = path.stat()
        key = (path, stamp.st_mtime_ns, stamp.st_size)
        if key not in _KEPT:
            try:
                entry = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            _KEPT[key] = {k: entry.get(k) for k in ("kind", "strips", "answer", "reason", "error")}
        found[int(path.stem)] = _KEPT[key]
    return found


def judge_of(about):
    """Who answers in a run: a model its arm names, else the simulated judge with its chance p of being right."""
    arm, named = about.get("arm") or {}, (about.get("judge") or {})
    name = arm.get("judge")
    if not isinstance(name, str) and isinstance(named, dict):
        name = named.get("name") or (named.get("settings") or {}).get("model")
    if isinstance(name, str) and name:
        shown = next((said for part, said in JUDGES.items() if part in name.lower()), name)
        return {"name": shown, "simulated": False, "p": None}
    p = about.get("p", (arm.get("changes") or {}).get("p"))
    return {"name": "simulated judge", "simulated": True, "p": p}


def chosen(entry):
    """The favorite that a round leaves behind."""
    return entry["favorite"] if entry.get("installed") is None else entry["installed"]


def moments(entry, asked, M):
    """What the judge was asked in a round: every comparison of a rival with the favorite that it answered, and the
    grade of the favorite it leaves, with the strips and one reason when the run kept them. A rival whose vote is None
    was never put to the judge, as while a run is held open. The answers of one rival are its
    consecutive comparisons of the same two strips, the rival's first, as judge.vote asks them."""
    total, calls = entry.get("total_calls"), entry.get("calls")
    mine = [asked[n] for n in range(total - calls + 1, total + 1) if n in asked] if total and calls else []
    chunks = []
    for e in (e for e in mine if e["kind"] == "compare" and e.get("strips")):
        if chunks and set(chunks[-1][0]["strips"]) == set(e["strips"]):
            chunks[-1].append(e)
        else:
            chunks.append([e])
    old, found = entry["favorite"], []
    votes = {j: v for j, v in (entry.get("votes") or {}).items() if v is not None}
    for (j, v), chunk in zip(votes.items(), [*chunks, *[None] * len(votes)]):
        j = int(j)
        winner = None if v is None or v == M / 2 else j if v > M / 2 else old
        strips = list(chunk[0]["strips"]) if chunk else None
        reason = None
        if chunk:
            said = [e for e in chunk if e.get("reason")]
            right = [e for e in said if winner is not None and isinstance(e.get("answer"), int)
                     and e["strips"][e["answer"]] == strips[0 if winner == j else 1]]
            reason = (right or said or [{}])[0].get("reason")
        found.append({"kind": "compare", "rival": j, "queen": old, "votes": v, "of": M, "winner": winner,
                      "switched": entry.get("installed") == j and entry.get("by") == "judge", "reason": reason,
                      "strips": strips})
    if entry.get("y") is not None:
        graded = next((e for e in reversed(mine) if e["kind"] == "grade"), None)
        found.append({"kind": "grade", "label": chosen(entry), "grade": entry["y"],
                      "reason": graded.get("reason") if graded else None,
                      "strips": list(graded["strips"]) if graded and graded.get("strips") else None})
    return found


def _ids(entry):
    return list(entry["labels"]) if "labels" in entry else list(range(len(entry["z"])))


def _at(entry, key, row, default=None):
    """Row `row` of a round's list `key`, or `default` where the list is missing or shorter, as when K changed."""
    values = entry.get(key)
    return values[row] if isinstance(values, list) and row < len(values) else default


def _living(entry, row):
    alive = entry.get("alive")
    if isinstance(alive, dict):
        alive = [alive.get(str(k), alive.get(k, True)) for k in _ids(entry)]
    w = _at(entry, "w", row, 1.0)
    return bool(_at({"alive": alive}, "alive", row, True)) and w is not None and w > 0


def described(about):
    """What a run is, from its config.yaml: its task, arm, level, seed and judge. An arm named after its judge is the
    method's."""
    job = about.get("job") or {}
    arm = job.get("learner", "run")
    arm = "TB-FPO" if arm == (about.get("arm") or {}).get("judge") else arm
    return {"task": TASKS.get(job.get("task"), job.get("task")), "arm": arm, "level": job.get("level"),
            "seed": job.get("seed"), "judge": judge_of(about)}


def read(folder):
    """Everything the page shows of the run in `folder`, as plain JSON: per round every ant, the dead of that round,
    the queen, the trust region and what the judge was asked; the end once there is one."""
    folder = Path(folder)
    settings = loaded(folder / "settings.json") or {}
    about = yaml.safe_load((folder / "config.yaml").read_text())
    log, result = read_log(folder / "rounds.jsonl"), loaded(folder / "result.json")
    job, scales = about.get("job") or {}, np.asarray(about["scales"], float)
    task, M = job.get("task"), settings.get("M", 4)
    shown, asked = chart(task, scales, log, result), archive(folder / ARCHIVE)
    rounds, last, places = [], {}, []
    for entry in log:
        ids, bins = _ids(entry), entry.get("bins") or []
        ants, died, living = [], [], set()
        for row, k in enumerate(ids):
            if not _living(entry, row):
                continue
            living.add(k)
            z, spread = entry["z"][row], _at(entry, "spread", row)
            if finite(spread) and finite(z):
                (x, y), more = shown.place(z, _at(entry, "limp", row))
                last[k] = {"x": x, "y": y, **more}
                kind = "queen" if k == entry["favorite"] else "aside" if row < len(bins) and bins[row] in ASIDE \
                    else "explorer"
            elif k in last:
                kind = "queen" if k == entry["favorite"] else "aside"
            else:
                continue
            ants.append({"k": k, **last[k], "w": _at(entry, "w", row, 1 / len(ids)), "J": _at(entry, "J", row),
                         "s": kind})
            places.append([last[k]["x"], last[k]["y"]])
        before = rounds[-1]["living"] if rounds else set()
        why = {str(k): v for k, v in (entry.get("pruned") or {}).items()}
        died = [{"k": k, "x": last[k]["x"], "y": last[k]["y"], "why": WHY.get(why.get(str(k)), why.get(str(k)))}
                for k in sorted(before - living) if k in last]
        queen = entry["favorite"]
        row = ids.index(queen) if queen in ids else None
        z = entry["z"][row] if row is not None else None
        trust = shown.trust(z, entry["rho"]) if finite(z) and entry.get("rho") is not None else None
        rounds.append({"round": entry["round"], "c": entry.get("c"), "rho": entry.get("rho"), "queen": queen,
                       "next": chosen(entry), "J": _at(entry, "J", row) if row is not None else None,
                       "alive": len(living), "trust": trust, "ants": ants, "died": died,
                       "moments": moments(entry, asked, M), "living": living})
    end = None
    if result:
        found = shown.place(result["z"]) if finite(result.get("spread")) and finite(result.get("z")) else None
        end = {"label": result["favorite"], "J": result.get("J"), "rounds": result.get("rounds"),
               "stop": STOPS.get(result.get("stop"), result.get("stop")), "acceptable": result.get("acceptable"),
               "x": found[0][0] if found else None, "y": found[0][1] if found else None,
               **(found[1] if found else {}),
               **(shown.end(result["z"]) if found else {"gait": None, "words": None, "route": None})}
        places += [found[0]] if found else []
    for r in rounds:
        r.pop("living")
    what = described(about)
    level = f", reward level {what['level']}" if what["level"] else ""
    data = tidy({"title": f"{what['task']}{level} · {what['arm']} · seed {job.get('seed', '?')}",
                 "task": task, "K": max([settings.get("K", 0), *(len(e["z"]) for e in log)]), "live": result is None,
                 "judge": what["judge"], "map": {"kind": shown.kind, **shown.frame(np.reshape(places, (-1, 2)))},
                 "settings": {k: settings.get(k) for k in ("c_stop", "y_stop", "rho_min", "rho_max", "M", "delta")},
                 "rounds": rounds, "end": end, "folder": folder.name})
    return {**data, "updated": (folder / "rounds.jsonl").stat().st_mtime if log else None}


def stamp(folder, names=("settings.json", "config.yaml", "rounds.jsonl", "result.json", ARCHIVE)):
    """A tag that changes whenever any of the files `names` changes, by default all that `read` reads."""
    folder, parts = Path(folder), []
    for name in names:
        path = folder / name
        if path.exists():
            s = path.stat()
            parts.append(f"{name}:{s.st_size}:{s.st_mtime_ns}")
    return '"' + hashlib.sha1("|".join(parts).encode()).hexdigest()[:20] + '"'


def page(data, poll):
    """The HTML of the page with `data` in it: a run's colony, or a study's index when the data has `runs`. No text in
    the data can end the script that holds it."""
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.read_text().replace(POLL_PLACEHOLDER, "true" if poll else "false").replace(PLACEHOLDER, text)


def write(folder, out, index=None):
    """Writes the replay of the run in `folder` as one page, with the strips the judge saw inside, and returns its
    path. `index` is the address of the index it is part of, if any."""
    folder, out = Path(folder), Path(out)
    data = read(folder)
    names = {s for r in data["rounds"] for m in r["moments"] for s in m["strips"] or []}
    data["images"] = {n: "data:image/png;base64," + base64.b64encode((folder / ARCHIVE / n).read_bytes()).decode()
                      for n in sorted(names) if (folder / ARCHIVE / n).is_file()}
    if index:
        data["index"] = index
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(data, poll=False))
    return out


def is_run(folder):
    """Whether `folder` holds a run of the method: its rounds, or the settings of one that has not ended a round."""
    folder = Path(folder)
    return (folder / "rounds.jsonl").is_file() or ((folder / "settings.json").is_file() and
                                                   (folder / "config.yaml").is_file())


def runs_in(roots):
    """Every run in the study folders `roots`, at most DEEP folders down, by name: the path from its study to it,
    after the study's own name when there are several. A folder that is not there yet has none."""
    roots, found = [Path(r) for r in roots], {}

    def walk(folder, parts):
        if is_run(folder):
            found["/".join(parts) or folder.resolve().name] = folder
            return
        try:
            children = sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
        except OSError:
            return
        for child in children if len(parts) < DEEP else []:
            walk(child, [*parts, child.name])

    for root in roots:
        walk(root, [root.resolve().name] if len(roots) > 1 else [])
    return dict(sorted(found.items()))


def file_of(name):
    """The file of a run's replay in a folder of pages: its name with its folders joined by "__"."""
    return name.replace("/", "__") + ".html"


def locks():
    """The files that a process on this machine holds a lock on, as /proc/locks names them (device:inode), or None
    where nobody can tell."""
    try:
        return set(re.findall(r"\b([0-9a-f]+:[0-9a-f]+:\d+)\b", Path("/proc/locks").read_text()))
    except OSError:
        return None


def _lock(folder):
    """How /proc/locks names the lock file that trials.run holds while it trains the run in `folder`."""
    try:
        s = (folder / "lock").stat()
    except FileNotFoundError:
        return None
    return f"{os.major(s.st_dev):02x}:{os.minor(s.st_dev):02x}:{s.st_ino}"


_SUMMED = {}
SUMMED_FROM = ("settings.json", "config.yaml", "rounds.jsonl", "result.json", "outcome.json")


def _sum(folder):
    about = yaml.safe_load((folder / "config.yaml").read_text()) or {}
    settings = loaded(folder / "settings.json") or {}
    last, result, outcome = last_round(folder / "rounds.jsonl"), loaded(folder / "result.json"), loaded(
        folder / "outcome.json")
    task, scales = (about.get("job") or {}).get("task"), about.get("scales") or []
    favorite = result["favorite"] if result else chosen(last) if last else None
    ids = _ids(last) if last else []
    row = ids.index(favorite) if favorite in ids else None
    J = result.get("J") if result else _at(last, "J", row) if row is not None else None
    measured = (outcome or {}).get("measured") or {}
    logged = _at(last, "limp", row) if row is not None else None
    limp, final = (measured["limp"], True) if finite(measured.get("limp")) else (
        (logged, False) if finite(logged) else (None, False))
    z = result.get("z") if result else _at(last, "z", row) if row is not None else None
    way = None
    if task == "point_mass" and len(scales) == 16 and finite(z):
        way = WAYS.get(route(path(z, scales), arena()), "not around the pillar")
    rounds = last["round"] + 1 if last else (result or {}).get("rounds", 0)
    newest = next((folder / n for n in ("result.json", "rounds.jsonl", "settings.json", "config.yaml")
                   if (folder / n).exists() and (n != "result.json" or result)), folder)
    return {**described(about), "rounds": rounds, "K": max(settings.get("K", 0), len(last["z"]) if last else 0),
            "alive": sum(_living(last, r) for r in range(len(last["z"]))) if last else None, "J": J,
            "limp": limp, "final": final, "route": way, "updated": round(newest.stat().st_mtime),
            "stop": (result or {}).get("stop"), "stopped_because": STOPS.get((result or {}).get("stop")),
            "acceptable": (result or {}).get("acceptable"), "state": "finished" if result else None}


def summary(folder, held=None):
    """What the index says of the run in `folder`, from the last round written to its end: what it is, how far it got,
    its favorite's return and limp (the measured one once it is finished, else the last logged), the way a point mass
    goes, and its state: finished, training while a process holds its lock (one of `held`, from `locks`), or stopped
    before its end. With `held` None nobody can tell the last two apart: not finished."""
    folder = Path(folder)
    tag = stamp(folder, SUMMED_FROM)
    if _SUMMED.get(folder, (None,))[0] != tag:
        _SUMMED[folder] = (tag, _sum(folder))
    found = dict(_SUMMED[folder][1])
    if found["state"] is None:
        found["state"] = "not finished" if held is None else "training" if _lock(folder) in held else "stopped"
    return found


def study(roots, link, found=None):
    """The index of every run under the study folders `roots`, or of those `found` there: per run what `summary` says,
    its name, its group (the folders from the study to it) and `link(name)`, the address of its page. The studies keep
    the order they were given in. A run that cannot be read yet says why."""
    found, held, rows = runs_in(roots) if found is None else found, locks(), []
    for name, folder in found.items():
        try:
            row = summary(folder, held)
        except (OSError, ValueError, LookupError, TypeError, AttributeError, yaml.YAMLError) as error:
            row = {"error": f"cannot be read yet: {error}"}
        rows.append({"name": name, "group": name.rpartition("/")[0], "folder": Path(name).name, "href": link(name),
                     **row})
    studies = [Path(r).resolve().name for r in roots]
    first = lambda name: studies.index(name.split("/")[0]) if len(roots) > 1 and name.split("/")[0] in studies else 0
    order = lambda r: (first(r["name"]), r["group"], str(r.get("task")), r.get("level") or 0, str(r.get("arm")),
                       r.get("seed") if isinstance(r.get("seed"), int) else -1, r["name"])
    return tidy({"study": studies, "runs": sorted(rows, key=order)})


def write_study(roots, out):
    """Writes the replay of every run under the study folders `roots` as out/<file_of(name)> and out/index.html, which
    lists and links them, and returns the index's path. Every page works offline on its own."""
    out, found = Path(out), runs_in(roots)
    data = study(roots, file_of, found)
    for row in data["runs"]:
        try:
            if not row.get("error"):
                write(found[row["name"]], out / row["href"], index="index.html")
        except (OSError, ValueError, LookupError, TypeError, AttributeError, yaml.YAMLError) as error:
            row["error"] = f"cannot be read yet: {error}"
        if row.get("error"):
            row["href"] = None
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page({**data, "written": round(time.time())}, poll=False))
    return out / "index.html"


class Watched:
    """The page's data of one run, read again only when its files change. `index` is the address of the index it is
    part of, if any."""

    def __init__(self, folder, index=None):
        self.folder, self.index, self.kept = Path(folder), index, (None, None)

    def current(self):
        tag = stamp(self.folder)
        if self.kept[0] != tag:
            self.kept = (tag, {**read(self.folder), "stamp": tag, **({"index": self.index} if self.index else {})})
        return self.kept


def _of_run(run, where, seen):
    """The answer about `where` below a run's address: its page, its data unless the tag `seen` is still its own, or
    one of the strips its judge saw. Nothing else of its folder."""
    strip = re.fullmatch(r"/judge/([\w-]+\.png)", where)
    if where in ("/", "/index.html"):
        return 200, page(run.current()[1], poll=True).encode(), "text/html; charset=utf-8", {"Cache-Control": "no-store"}
    if where == "/colony.json":
        tag, data = run.current()
        if seen == tag:
            return 304, b"", None, {"ETag": tag}
        return 200, json.dumps(data, separators=(",", ":")).encode(), "application/json", {
            "ETag": tag, "Cache-Control": "no-store"}
    if strip and (run.folder / ARCHIVE / strip.group(1)).is_file():
        return 200, (run.folder / ARCHIVE / strip.group(1)).read_bytes(), "image/png", {
            "Cache-Control": "max-age=86400"}
    return 404, b"not here", None, {}


def _serving(route, port):
    """A server on this machine only, not yet started, that answers every GET with `route(path, If-None-Match)`. A run
    that cannot be read yet gets a 503, and the page keeps what it has."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                code, body, kind, headers = route(urllib.parse.urlparse(self.path).path,
                                                  self.headers.get("If-None-Match"))
            except (OSError, ValueError, LookupError, TypeError, AttributeError, yaml.YAMLError) as error:
                code, body, kind, headers = 503, f"cannot be read yet: {error}".encode(), None, {}
            self.send_response(code)
            for name, value in {"Content-Type": kind or "text/plain; charset=utf-8", "Content-Length": str(len(body)),
                                **headers}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)


def server(folder, port):
    """A server of the page of the run in `folder` on this machine only, not yet started: the page, its data, which
    the page asks for again every few seconds, and the strips the judge saw. Nothing else of the folder is served."""
    run = Watched(Path(folder).resolve())
    return _serving(lambda where, seen: _of_run(run, where, seen), port)


def study_server(roots, port):
    """A server of the index of every run under the study folders `roots` at /, its data at /study.json, and each
    run's page as `server` has it at /run/<name>/. The folders are looked through again whenever the index is asked
    for or an unknown run is, so new runs show up without a restart."""
    roots, known, watched = [Path(r).resolve() for r in roots], {"runs": {}}, {}
    link = lambda name: "/run/" + urllib.parse.quote(name) + "/"

    def index():
        known["runs"] = found = runs_in(roots)
        data = study(roots, link, found)
        body = json.dumps(data, separators=(",", ":"))
        return {**data, "stamp": '"' + hashlib.sha1(body.encode()).hexdigest()[:20] + '"'}

    def which(rest):
        for found in (known["runs"], None):
            if found is None:
                known["runs"] = found = runs_in(roots)
            name = max((n for n in found if rest == n or rest.startswith(n + "/")), key=len, default=None)
            if name:
                return name, found[name]
        return None, None

    def route(where, seen):
        if where in ("/", "/index.html"):
            return 200, page(index(), poll=True).encode(), "text/html; charset=utf-8", {"Cache-Control": "no-store"}
        if where == "/study.json":
            data = index()
            if seen == data["stamp"]:
                return 304, b"", None, {"ETag": data["stamp"]}
            return 200, json.dumps(data, separators=(",", ":")).encode(), "application/json", {
                "ETag": data["stamp"], "Cache-Control": "no-store"}
        rest = urllib.parse.unquote(where[len("/run/"):]) if where.startswith("/run/") else None
        name, folder = which(rest) if rest else (None, None)
        if name is None:
            return 404, b"not here", None, {}
        if rest == name:
            return 301, b"", None, {"Location": link(name)}
        if name not in watched or watched[name].folder != folder:
            watched[name] = Watched(folder, index="/")
        return _of_run(watched[name], rest[len(name):], seen)

    return _serving(route, port)


def _forever(running, what):
    print(f"Watching {what} at http://127.0.0.1:{running.server_address[1]}/ (Ctrl+C stops)", flush=True)
    try:
        running.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        running.server_close()


def serve(folder, port):
    """Shows the run in `folder` at http://127.0.0.1:port until stopped."""
    _forever(server(folder, port), folder)


def serve_study(roots, port):
    """Shows the index of every run under the study folders `roots` at http://127.0.0.1:port until stopped."""
    count = len(runs_in(roots))
    _forever(study_server(roots, port), f"{count} run{'s' * (count != 1)} of {', '.join(map(str, roots))}")
