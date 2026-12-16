"""A run of the method as an ant colony, to watch while it trains: every label is an ant on a map of what it does, as
big as its share of the robots, with a fading trail of where it was. Pruned labels die where they stood, the favorite
is the queen inside its trust circle, and the judge's questions flash up with the strips it was shown. `serve` shows a
run live in the browser, `write` keeps one as a single page that works offline. Nothing here imports JAX, so watching
never touches the GPU that the run trains on."""

import base64
import hashlib
import http.server
import json
import math
import re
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
WHY = {"duplicate": "it did what a label that earns more does", "outside": "it was outside the trust circle",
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
        rows = [z for e in log for z, s in zip(e["z"], e["spread"]) if finite(s) and finite(z)]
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
    """Every round that was written to its end. A line that is still being written is left for the next look."""
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    return [json.loads(line) for line in lines if line.endswith("\n") and line.strip()]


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
    """What the judge was asked in a round: every comparison of a rival with the favorite and the grade of the
    favorite it leaves, with the strips and one reason when the run kept them. The answers of one rival are its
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
    for (j, v), chunk in zip((entry.get("votes") or {}).items(), [*chunks, *[None] * len(entry.get("votes") or {})]):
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


def _living(entry, row):
    alive = entry.get("alive")
    if isinstance(alive, dict):
        alive = [alive.get(str(k), alive.get(k, True)) for k in _ids(entry)]
    w = (entry.get("w") or [1.0] * len(entry["z"]))[row]
    return (alive is None or bool(alive[row])) and w is not None and w > 0


def read(folder):
    """Everything the page shows of the run in `folder`, as plain JSON: per round every ant, the dead of that round,
    the queen, the trust circle and what the judge was asked; the end once there is one."""
    folder = Path(folder)
    settings = json.loads((folder / "settings.json").read_text())
    about = yaml.safe_load((folder / "config.yaml").read_text())
    log, done = read_log(folder / "rounds.jsonl"), folder / "result.json"
    result = json.loads(done.read_text()) if done.exists() else None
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
            z, spread = entry["z"][row], entry["spread"][row]
            if finite(spread) and finite(z):
                (x, y), more = shown.place(z, (entry.get("limp") or [None] * len(ids))[row])
                last[k] = {"x": x, "y": y, **more}
                kind = "queen" if k == entry["favorite"] else "aside" if row < len(bins) and bins[row] in ASIDE \
                    else "explorer"
            elif k in last:
                kind = "queen" if k == entry["favorite"] else "aside"
            else:
                continue
            ants.append({"k": k, **last[k], "w": entry["w"][row] if entry.get("w") else 1 / len(ids),
                         "J": entry["J"][row], "s": kind})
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
                       "next": chosen(entry), "J": entry["J"][row] if row is not None else None,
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
    arm = job.get("learner", "run")
    arm = "TB-FPO" if arm == (about.get("arm") or {}).get("judge") else arm
    data = tidy({"title": f"{TASKS.get(task, task)} · {arm} · seed {job.get('seed', '?')}",
                 "task": task, "K": settings.get("K", len(log[0]["z"]) if log else 0), "live": result is None,
                 "judge": judge_of(about), "map": {"kind": shown.kind, **shown.frame(np.reshape(places, (-1, 2)))},
                 "settings": {k: settings.get(k) for k in ("c_stop", "y_stop", "rho_min", "rho_max", "M", "delta")},
                 "rounds": rounds, "end": end, "folder": folder.name})
    return {**data, "updated": (folder / "rounds.jsonl").stat().st_mtime if log else None}


def stamp(folder):
    """A tag that changes whenever anything that `read` reads changes."""
    folder, parts = Path(folder), []
    for name in ("settings.json", "config.yaml", "rounds.jsonl", "result.json", ARCHIVE):
        path = folder / name
        if path.exists():
            s = path.stat()
            parts.append(f"{name}:{s.st_size}:{s.st_mtime_ns}")
    return '"' + hashlib.sha1("|".join(parts).encode()).hexdigest()[:20] + '"'


def page(data, poll):
    """The HTML of the page with `data` in it. No text in the data can end the script that holds it."""
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.read_text().replace(POLL_PLACEHOLDER, "true" if poll else "false").replace(PLACEHOLDER, text)


def write(folder, out):
    """Writes the replay of the run in `folder` as one page, with the strips the judge saw inside, and returns its
    path."""
    folder, out = Path(folder), Path(out)
    data = read(folder)
    names = {s for r in data["rounds"] for m in r["moments"] for s in m["strips"] or []}
    data["images"] = {n: "data:image/png;base64," + base64.b64encode((folder / ARCHIVE / n).read_bytes()).decode()
                      for n in sorted(names) if (folder / ARCHIVE / n).is_file()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(data, poll=False))
    return out


def server(folder, port):
    """A server of the page of the run in `folder` on this machine only, not yet started: the page, its data, which
    the page asks for again every few seconds, and the strips the judge saw. Nothing else of the folder is served."""
    folder, kept = Path(folder).resolve(), {}

    def current():
        tag = stamp(folder)
        if kept.get("tag") != tag:
            kept.update(tag=tag, data={**read(folder), "stamp": tag})
        return tag, kept["data"]

    class Handler(http.server.BaseHTTPRequestHandler):
        def send(self, code, body=b"", kind="text/plain; charset=utf-8", **headers):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            where = urllib.parse.urlparse(self.path).path
            strip = re.fullmatch(r"/judge/([\w-]+\.png)", where)
            if where in ("/", "/index.html"):
                self.send(200, page(current()[1], poll=True).encode(), "text/html; charset=utf-8",
                          Cache_Control="no-store")
            elif where == "/colony.json":
                tag, data = current()
                if self.headers.get("If-None-Match") == tag:
                    return self.send(304, ETag=tag)
                self.send(200, json.dumps(data, separators=(",", ":")).encode(), "application/json", ETag=tag,
                          Cache_Control="no-store")
            elif strip and (folder / ARCHIVE / strip.group(1)).is_file():
                self.send(200, (folder / ARCHIVE / strip.group(1)).read_bytes(), "image/png",
                          Cache_Control="max-age=86400")
            else:
                self.send(404, b"not here")

        def log_message(self, *args):
            pass

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(folder, port):
    """Shows the run in `folder` at http://127.0.0.1:port until stopped."""
    running = server(folder, port)
    print(f"Watching {folder} at http://127.0.0.1:{running.server_address[1]}/ (Ctrl+C stops)", flush=True)
    try:
        running.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        running.server_close()
