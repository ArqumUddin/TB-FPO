"""The search of one finished run as a video: what every label does, beside where it is in feature space (Section 7.4).

The feature space is drawn from the log alone: `plane` and `view` turn it into numbers, and `page` into a picture.
Only `film` needs a simulator, to repeat what the policies of every round did.
"""

import itertools
import json
import math
import textwrap
import typing

import jax
import mediapy
import numpy as np
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

from tb_fpo import census, evaluation, features, fpopp, rounds, strips, tasks, trials

# Pixels
WIDTH, HEIGHT, SPLIT = 1440, 900, 800  # rollouts on the left of SPLIT, feature space on the right
TOP, BOTTOM, CAPTION, GAP = 64, 84, 48, 12
LARGEST = (640, 480)  # what MuJoCo draws without a change to the model

# Four hues cannot all be told apart by everybody. So a label is known by its number, and the color says its part.
FAVORITE, CHALLENGER, BAND = "#257de0", "#f47230", "#e7e2f6"
INK, QUIET, FAINT = "#191919", "#666666", "#c9c9c9"

MEANS = {"favorite": "the favorite", "rival": "rival: ties but differs", "ahead": "ahead: earns more",
         "behind": "behind: earns too little", "duplicate": "duplicate: does the same",
         "mixed": "mixed: no one behavior"}
STOPS = {"confident": "confident in a favorite with good grades", "budget": "the judge's budget is spent",
         "simulation budget": "the simulation budget is spent", "judged": "the judge has chosen among all labels"}


# The feature space in two dimensions


def entries(task):
    """What every entry of the feature vector is, in the order of features.finish and features.snapshots."""
    if task in features.SNAPSHOTS:
        m = features.SNAPSHOTS[task]
        what = {"push_t": ["pusher x", "pusher y", "block x", "block y", "cosine of the block's angle",
                           "sine of the block's angle"],
                "xarm_reach": ["hand x", "hand y", "hand z"], "point_mass": ["x", "y"]}[task]
        return [f"{name} at {'the end' if i == m else f'{i}/{m}'}" for i in range(1, m + 1) for name in what]
    robot = task == "walker"
    body = "torso" if robot else "body"
    feet = ["right foot", "left foot"] if robot else [f"{end} {side} foot" for end in ("front", "hind")
                                                     for side in ("left", "right")]
    pairs = ["feet"] if robot else [f"{a} and {b}".replace(" foot", "") for a, b in itertools.combinations(feet, 2)]
    return [f"{body} height", f"{body} height's variation", f"{body} tilt",
            *(["speed"] if robot else ["forward speed", "sideways speed", "agreement of heading and travel"]),
            *(f"{foot}'s height" for foot in feet), *(f"{foot}'s height's variation" for foot in feet),
            *(f"{foot} on the ground" for foot in feet), *(f"{pair} in the same state" for pair in pairs),
            *(["right foot ahead"] if robot else ["right front foot ahead", "right hind foot ahead"])]


class Plane(typing.NamedTuple):
    """Two directions of the feature space, the same for a whole run."""
    center: np.ndarray  # (d,)
    axes: np.ndarray  # (2, d), unit vectors at a right angle
    shares: np.ndarray  # of all the variance that each direction shows
    names: list


def plane(log, names):
    """The two directions in which the labels differ most, from all rounds together (a PCA).

    The two single entries that vary most would be easier to name. But entries change together: they would often be the
    heights of both feet, or the same coordinate at two instants, which is one thing seen twice. These two directions
    keep as much of the distances as any two can, so that the labels look about as far apart as they are. Each is named
    by its largest entries.
    """
    rows = [z for e in log for z, spread in zip(e["z"], e["spread"]) if math.isfinite(spread)]
    z = np.reshape(np.array(rows, float), (-1, len(names)))
    z = z[np.isfinite(z).all(axis=1)]
    center = z.mean(axis=0) if len(z) else np.zeros(len(names))
    # With all of its rows, as there may be fewer labels than directions.
    _, size, axes = np.linalg.svd(np.vstack([z - center, np.zeros(len(names))]), full_matrices=True)
    size, axes = np.concatenate([size, [0, 0]])[:2], axes[:2]
    total = ((z - center) ** 2).sum()
    shares = size**2 / total if total > 0 else np.zeros(2)
    # The sign of a direction means nothing. Its largest entry is made to grow to the right and upward.
    axes = axes * np.sign(axes[[0, 1], np.abs(axes).argmax(axis=1)])[:, None]

    def name(axis, share):
        first, second = np.argsort(-np.abs(axis), kind="stable")[:2]
        said = f"+ {names[first]}"
        if abs(axis[second]) > 0.5 * abs(axis[first]):
            said += f", {'+' if axis[second] > 0 else '-'} {names[second]}"
        return f"{said} ({100 * share:.0f}% of what changes)"
    return Plane(center, axes, shares, [name(a, s) for a, s in zip(axes, shares)])


def project(plane, z, delta):
    """Places on the screen in units of delta. Their distance there is never more than D, and is D within the plane."""
    # D is a mean over the entries and not a sum.
    return (np.asarray(z, float) - plane.center) @ plane.axes.T / len(plane.center) ** 0.5 / delta


# One round, in numbers


class Verdict(typing.NamedTuple):
    winner: np.ndarray  # places on the screen. The order means nothing in a draw
    loser: np.ndarray
    draw: bool
    now: bool  # given in the round that is shown


class View(typing.NamedTuple):
    """All that is drawn of one round, with distances in units of delta."""
    title: str
    event: str  # what happened, in a sentence
    labels: list  # whose rollouts are shown
    captions: list  # two lines for each of them
    favorite: int  # while the round ran
    after: int  # and from then on
    places: np.ndarray  # (K, 2), not a number for a label without a behavior
    returns: np.ndarray  # (K,), above the best of any favorite, in units of epsilon
    ring: np.ndarray | None  # its center
    radius: float
    targets: dict
    verdicts: list


def _places(entry, plane, delta):
    shown = np.isfinite(np.array(entry["spread"], float))[:, None]
    return np.where(shown, project(plane, entry["z"], delta), np.nan)


def _verdicts(entry, places, M, now):
    found = []
    for j, v in entry.get("votes", {}).items():
        rival, favorite = places[int(j)], places[entry["favorite"]]
        if v is not None and np.isfinite([rival, favorite]).all():
            winner, loser = (rival, favorite) if v > M / 2 else (favorite, rival)
            found.append(Verdict(winner, loser, v == M / 2, now))
    return found


def event(entry, settings):
    old, new = entry["favorite"], entry["installed"]
    votes = {j: v for j, v in entry.get("votes", {}).items() if v is not None}
    if new is None:
        said = [f"label {j} got {v} of {settings['M']}" for j, v in votes.items()]
        return f"Label {old} holds. " + (f"The judge compared it: {', '.join(said)}." if said
                                         else "Nobody was compared.")
    why = (f"the judge preferred it in {votes[str(new)]} of {settings['M']} answers" if entry["by"] == "judge"
           else "its return is higher")
    return f"Label {new} replaces label {old}: {why}."


def _caption(entry, k, returns, settings):
    earns = f"return {entry['J'][k]:.1f} ({returns[k]:+z.1f} epsilon)"
    if not math.isfinite(entry["spread"][k]):
        return f"label {k}: no behavior", earns
    part = MEANS.get(entry["bins"][k], entry["bins"][k]) if "bins" in entry else ""
    f = entry["favorite"]
    away = float(census.distance(np.array(entry["z"][k]), np.array(entry["z"][f]))) / settings["delta"]
    known = k != f and math.isfinite(entry["spread"][f])
    return f"label {k}, {part}" if part else f"label {k}", earns + (f", D = {away:.1f} delta" if known else "")


def view(log, i, settings, plane):
    """Round i of a log, with everything from the rounds before it that is still to be seen."""
    delta, e, before = settings["delta"], log[i], log[i - 1] if i else None
    places = [_places(entry, plane, delta) for entry in log[: i + 1]]
    f = e["favorite"]
    # Around where the favorite was last measured when the round began, as that is the ring that training had.
    # Without the push there is none, whatever its radius would be.
    ring = places[i - 1][f] if before and e.get("beta") != 0 and np.isfinite(places[i - 1][f]).all() else None
    returns = (np.array(e["J"], float) - e["J_ref"]) / settings["epsilon"]
    title = f"Round {e['round']}    confidence {e['c']:.2f}    radius {e['rho'] / delta:.1f} delta"
    return View(title, event(e, settings), list(range(len(e["J"]))),
                [_caption(e, k, returns, settings) for k in range(len(e["J"]))], f, trials.chosen(e), places[i],
                returns, ring, e["rho"] / delta,
                {int(k): project(plane, t, delta) for k, t in e.get("targets", {}).items()},
                [v for n, entry in enumerate(log[: i + 1]) for v in _verdicts(entry, places[n], settings["M"], n == i)])


def ending(result):
    text = (f"Stopped after {result['rounds']} rounds: {STOPS.get(result['stop'], result['stop'])}. "
            f"What is left is label {result['favorite']}")
    text += ", and its return is below the band." if result["slipped"] else ", inside the band."
    return text + ("" if result["acceptable"] else " Its grades are too low, so the run found no acceptable behavior.")


def last_view(log, result, settings, plane):
    """What is left when the run is over: the final policy, and all verdicts."""
    shown, k, K = view(log, len(log) - 1, settings, plane), result["favorite"], len(log[-1]["J"])
    places, returns = np.full((K, 2), np.nan), np.full(K, np.nan)
    if math.isfinite(result["spread"]):
        places[k] = project(plane, result["z"], settings["delta"])
    returns[k] = (result["J"] - result["J_ref"]) / settings["epsilon"]
    return shown._replace(
        title="The end", event=ending(result), labels=[k], favorite=k, after=k, places=places, returns=returns,
        captions=[(f"label {k}, the final policy", f"return {result['J']:.1f} ({returns[k]:+z.1f} epsilon)")],
        ring=None, targets={}, verdicts=[v._replace(now=False) for v in shown.verdicts])


def limits(log, settings, plane, more=()):
    """A square that holds everything that any round shows, so that all rounds have the same scale."""
    points = [np.zeros((1, 2)), np.reshape(more, (-1, 2))]
    for i in range(len(log)):
        v = view(log, i, settings, plane)
        points += [v.places, *(t[None] for t in v.targets.values())]
        points += [v.ring + v.radius * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])] if v.ring is not None else []
    points = np.concatenate(points)
    points = points[np.isfinite(points).all(axis=1)]
    low, high = points.min(axis=0), points.max(axis=0)
    half = max((high - low).max() / 2, 1.0) * 1.1
    return [(c - half, c + half) for c in (low + high) / 2]


# One round, as a picture


def draw_space(axes, view, plane, limits):
    """The favorite, the challengers, the ring and the verdicts so far."""
    if view.ring is not None:
        ring = Circle(view.ring, view.radius, fill=False, edgecolor=QUIET, linestyle=(0, (5, 4)), linewidth=1.5,
                      zorder=2)
        ring.set_gid("ring")
        axes.add_patch(ring)
    for v in view.verdicts:
        color, width, above = (INK, 2.0, 4) if v.now else (FAINT, 1.2, 1)
        if v.draw:
            axes.plot(*zip(v.winner, v.loser), color=color, linewidth=width, linestyle=":", zorder=above, gid="draw")
        else:
            # Both ends stop short of the labels, which would otherwise hide the head.
            axes.annotate("", v.winner, v.loser, gid="verdict", zorder=above, arrowprops={
                "arrowstyle": "-|>", "color": color, "linewidth": width, "mutation_scale": 16, "shrinkA": 11,
                "shrinkB": 12})
    for k, place in view.targets.items():
        axes.plot(*place, marker="x", color=CHALLENGER, markersize=9, markeredgewidth=2, zorder=3)
        axes.annotate(str(k), place, (7, 5), textcoords="offset points", fontsize=10, color=QUIET, zorder=3)
    near, shown = 0.035 * (limits[0][1] - limits[0][0]), []
    for k in sorted(range(len(view.places)), key=lambda k: k != view.favorite):
        place = view.places[k]
        if not np.isfinite(place).all():
            continue
        favorite = k == view.favorite
        axes.plot(*place, marker="o", markersize=19, markeredgewidth=2.5, zorder=6 if favorite else 5,
                  color=FAVORITE if favorite else "white", markeredgecolor=FAVORITE if favorite else CHALLENGER)
        hidden = sum(np.linalg.norm(place - other) < near for other in shown)
        shown.append(place)
        # A label that lies under another one has its number beside it, each one at another angle.
        angle = math.radians(35 + 50 * hidden)
        offset = (20 * math.cos(angle), 20 * math.sin(angle)) if hidden else (0, 0)
        axes.annotate(str(k), place, offset, textcoords="offset points", ha="center", va="center", gid="label",
                      zorder=7, fontsize=11, fontweight="bold", color="white" if favorite and not hidden else INK)
    axes.set(xlim=limits[0], ylim=limits[1], aspect="equal")
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_major_locator(MaxNLocator(8, integer=True))  # short numbers, which leave room for the name
    # The share has its own line, as two names of entries can be as long as the axis.
    for write, name in zip((axes.set_xlabel, axes.set_ylabel), plane.names):
        write(name.replace(" (", "\n("), fontsize=9, color=QUIET)
    _quiet(axes)
    mark = lambda **style: Line2D([], [], linestyle="none", markersize=9, markeredgewidth=2, **style)
    axes.legend(handles=[
        mark(marker="o", color=FAVORITE, label="favorite"),
        mark(marker="o", color="white", markeredgecolor=CHALLENGER, label="challenger"),
        mark(marker="x", color=CHALLENGER, label="where one is sent"),
        Line2D([], [], color=QUIET, linestyle=(0, (5, 4)), label="ring of radius rho"),
        mark(marker=r"$\rightarrow$", color=INK, label="verdict, to the preferred one"),
        Line2D([], [], color=INK, linestyle=":", label="draw")],
        loc="upper center", bbox_to_anchor=(0.5, 1.12), ncols=3, fontsize=10, frameon=False, labelcolor=INK)


def draw_returns(axes, view, left=-5.0, right=3.0):
    """Every label's return and the band in which two returns count as equal."""
    axes.axvspan(-1, 1, color=BAND, zorder=0)
    axes.text(0, -0.62, "tie band", ha="center", va="bottom", fontsize=10, color=QUIET)
    for k, x in enumerate(view.returns):
        if not np.isfinite(x):
            continue
        favorite, inside = k == view.favorite, min(max(x, left + 0.15), right - 0.15)
        # What lies outside is at the edge as an arrow, with how far out it is.
        marker = "o" if inside == x else "<" if x < left + 1 else ">"
        axes.plot(inside, k, marker=marker, markersize=10, markeredgewidth=2, zorder=3,
                  color=FAVORITE if favorite else "white", markeredgecolor=FAVORITE if favorite else CHALLENGER)
        if marker != "o":
            axes.annotate(f"{x:+.0f}", (inside, k), (10 if x < 0 else -10, 0), textcoords="offset points", fontsize=10,
                          va="center", ha="left" if x < 0 else "right", color=INK)
    axes.set(xlim=(left, right), ylim=(len(view.returns) - 0.4, -0.65), yticks=range(len(view.returns)))
    axes.set_yticklabels([f"label {k}" for k in range(len(view.returns))])
    axes.set_xlabel("return above the best of any favorite, in epsilon", fontsize=10, color=QUIET)
    _quiet(axes)


def _quiet(axes):
    axes.tick_params(colors=QUIET, labelsize=9, length=3)
    for name, spine in axes.spines.items():
        spine.set_visible(name in ("left", "bottom"))
        spine.set_color(FAINT)


def layout(K, size):
    """Where K pictures go, each as left, top, width and height in pixels. `size` gives their shape."""
    columns = math.ceil(K**0.5)
    rows = math.ceil(K / columns)
    cell = (SPLIT - GAP) // columns, (HEIGHT - TOP - BOTTOM) // rows
    room = min(cell[0] - GAP, LARGEST[0]), min(cell[1] - CAPTION - GAP, LARGEST[1])
    scale = min(room[0] / size[0], room[1] / size[1])
    width, height = (2 * int(scale * x / 2) for x in size)  # the video format wants even numbers
    margin = GAP + (cell[0] - GAP - width) // 2
    return [(margin + i % columns * cell[0], TOP + i // columns * cell[1] + CAPTION, width, height) for i in range(K)]


def compose(view, plane, limits, boxes):
    """Everything on the page but the rollouts."""
    # Not through pyplot, which keeps every figure and has settings that others can change.
    figure = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor="white")
    at = lambda left, top, width, height: (left / WIDTH, 1 - (top + height) / HEIGHT, width / WIDTH, height / HEIGHT)

    def write(x, y, text, size, color=INK, **more):
        figure.text(x / WIDTH, 1 - y / HEIGHT, text, fontsize=size, color=color, va="top", **more)
    write(2 * GAP, 18, view.title, 17, fontweight="bold")
    write(2 * GAP, HEIGHT - BOTTOM + 14, textwrap.fill(view.event, 80), 13)  # on the side of the rollouts
    for (left, top, *_), (name, numbers), k in zip(boxes, view.captions, view.labels):
        write(left, top - CAPTION + 6, name, 11.5, FAVORITE if k == view.favorite else INK, fontweight="bold")
        write(left, top - CAPTION + 26, numbers, 10.5, QUIET)
    draw_space(figure.add_axes(at(SPLIT + 80, 70, 520, 520)), view, plane, limits)
    write(SPLIT + 80, 654, "In units of delta. The ring is around where the favorite was one round before.\n"
          "Two directions do not show all of a distance: who is on the ring can appear inside it.", 9, QUIET)
    draw_returns(figure.add_axes(at(SPLIT + 80, 712, 520, 136)), view)
    return figure


def page(view, plane, limits, boxes):
    """The whole picture of a round, with empty space where the rollouts go."""
    canvas = FigureCanvasAgg(compose(view, plane, limits, boxes))
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


# The video


def _camera(view, env, size, seconds, fps):
    """The strip settings of judge_check.yaml, for a row of frames that follow each other at normal speed."""
    every = max(1, round(1 / (fps * env.dt)))
    frames = max(2, round(seconds / (every * env.dt)))
    return {**view, "size": size, "every": every, "frames": frames, "per_row": frames, "gap": 0}


def _actor(env, config, start_seed, steps):
    """Compiles what one policy does with one label, from the same start state whichever it is."""
    key = jax.random.PRNGKey(start_seed)

    @jax.jit
    def one(params, normalizer, label):
        act = fpopp.policy(params, normalizer, config, env, label=label)
        _, alive, poses = evaluation.rollout(env, act, key, 1, steps, record=strips.pose)
        return alive[:, 0], *(x[:, 0] for x in poses)

    def run(policy, label):
        # The final policy is stored with its critic. Without it, the same compiled program serves for all.
        params = {name: policy["params"][name] for name in ("policy", "policy_label")}
        return [np.asarray(x) for x in one(params, policy["normalizer"], label)]
    return run


def _frames(model, episode, camera):
    """One picture per moment, from strips.draw, which puts them next to each other."""
    alive, qpos, mocap = episode
    (width, height), n = camera["size"], camera["frames"]
    try:
        strip = strips.draw(model, qpos, mocap, alive, camera)
    except ValueError:  # the physics broke in the first step. The label is still part of the round
        return np.full((n, height, width, 3), 235, np.uint8)
    return strip.reshape(height, n, width, 3).swapaxes(0, 1)


def film(folder, out, views, seconds, fps, start_seed):
    """Writes the video of the finished run in `folder`, and returns how many frames it has.

    `views` are the cameras of judge_check.yaml by task. Every round is shown for `seconds`, at the speed of the
    simulation and with about `fps` frames per second.
    """
    if not (folder / "result.json").exists():
        raise ValueError(f"the run in {folder} is not finished, so it has no stopping point to show")
    result, settings = (json.loads((folder / f"{name}.json").read_text()) for name in ("result", "settings"))
    log = [json.loads(line) for line in (folder / "rounds.jsonl").read_text().splitlines()]
    about = yaml.safe_load((folder / "config.yaml").read_text())
    job, shown = about["job"], views[about["job"]["task"]]
    env = tasks.load(job["task"], job["rung"])
    config = fpopp.config_from_dict(about["learner"], {"labels": settings["K"], "label_dim": about["label_dim"]})

    seen = plane(log, entries(job["task"]))
    scale = limits(log, settings, seen, project(seen, result["z"], settings["delta"]) if math.isfinite(
        result["spread"]) else ())
    parts = [(view(log, i, settings, seen), f"policy_{e['round']:03}.pkl") for i, e in enumerate(log)]
    parts.append((last_view(log, result, settings, seen), "policy.pkl"))

    timing = _camera(shown, env, None, seconds, fps)
    steps = timing["first"] + timing["every"] * (timing["frames"] - 1) + 1
    if steps > config.episode_length:
        raise ValueError(f"{seconds} seconds from step {timing['first']} on are more than an episode of {job['task']} "
                         "has")
    run, frames = _actor(env, config, start_seed, steps), 0
    with mediapy.VideoWriter(out, (HEIGHT, WIDTH), fps=1 / (timing["every"] * env.dt), crf=20) as video:
        for part, name in parts:
            policy, boxes = rounds.load(folder / name), layout(len(part.labels), shown["size"])
            picture = page(part, seen, scale, boxes)
            moving = [_frames(env.mj_model, run(policy, k), {**timing, "size": box[2:]})
                      for k, box in zip(part.labels, boxes)]
            for i in range(timing["frames"]):
                for (left, top, width, height), label in zip(boxes, moving):
                    picture[top : top + height, left : left + width] = label[i]
                video.add_image(picture)
                frames += 1
    return frames
