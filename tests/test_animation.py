"""The animation of the search: what is drawn of a log, and that a whole run becomes a video that ends with the reason.
The logs are made up, and the policies in the one real video have never been trained."""

import dataclasses
import importlib.util
import itertools
import json
import math
import subprocess

import numpy as np
import pytest
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from tb_fpo import animation, census, features, rounds, trials
from tb_fpo.runlog import REPO
from test_ladder import a_phase, made_up_run

NO_BEHAVIOR = math.inf
SETTINGS = {"delta": 0.5, "epsilon": 6.0, "M": 4, "K": 3}
NAMES = [f"entry {i}" for i in range(4)]


def a_round(i, x, favorite=0, spread=(0.1, 0.1, 0.1), **changes):
    """Labels along the first entry. What they do apart from that is the same."""
    z = [[float(v), 1.0, 2.0, 3.0] for v in x]
    return {"round": i, "favorite": favorite, "installed": None, "by": None, "rho": 1.0, "J": [100.0, 99.0, 60.0],
            "J_ref": 100.0, "new_J_ref": 100.0, "z": z, "spread": list(spread), "votes": {}, "targets": {},
            "bins": ["favorite", "rival", "behind"], "c": 0.0, "ybar": 0.0, "calls": 0, "total_calls": 0, **changes}


LOG = [a_round(0, [0, 4, -2], votes={"1": 4, "2": None}, installed=1, by="judge"),
       a_round(1, [0, 4, -2], favorite=1, votes={"0": 1, "2": 2}, targets={"0": [8.0, 1.0, 2.0, 3.0]}),
       a_round(2, [0, 5, -2], favorite=1, spread=(0.1, 0.1, NO_BEHAVIOR))]


def on_screen(x):
    """Where a label at x along the first entry has to be, up to the middle of the picture. Four entries, delta 0.5."""
    return x / 2 / 0.5


# The plane


def test_the_plane_lies_along_what_changes_and_says_so():
    plane = animation.plane(LOG, NAMES)
    np.testing.assert_allclose(np.abs(plane.axes[0]), [1, 0, 0, 0], atol=1e-9)
    assert plane.shares[0] == pytest.approx(1) and plane.shares[1] == pytest.approx(0)
    assert "entry 0" in plane.names[0] and "100%" in plane.names[0]


def test_no_distance_on_the_screen_is_larger_than_the_real_one():
    rng = np.random.default_rng(0)
    log = [{"z": rng.normal(size=(3, 12)).tolist(), "spread": [0.1] * 3} for _ in range(5)]
    plane = animation.plane(log, [str(i) for i in range(12)])
    np.testing.assert_allclose(plane.axes @ plane.axes.T, np.eye(2), atol=1e-9)
    a, b = rng.normal(size=(2, 50, 12))
    shown = np.linalg.norm(animation.project(plane, a, 0.5) - animation.project(plane, b, 0.5), axis=1)
    real = census.distance(a, b) / 0.5
    assert (shown <= real + 1e-9).all()
    c = a + 3 * plane.axes[0] - 2 * plane.axes[1]  # and within the plane it is the same one
    shown = np.linalg.norm(animation.project(plane, a, 0.5) - animation.project(plane, c, 0.5), axis=1)
    np.testing.assert_allclose(shown, census.distance(a, c) / 0.5)


def test_labels_without_a_behavior_do_not_turn_the_plane():
    broken = [{"z": [[0.0, 9e9, 0, 0], *e["z"][1:]], "spread": [NO_BEHAVIOR, *e["spread"][1:]]} for e in LOG]
    np.testing.assert_allclose(np.abs(animation.plane(LOG + broken, NAMES).axes[0]), [1, 0, 0, 0], atol=1e-9)


@pytest.mark.parametrize("log", [[], [a_round(0, [1, 1, 1], spread=[NO_BEHAVIOR] * 3)], [a_round(0, [1, 1, 1])]],
                         ids=["no round", "no behavior", "all alike"])
def test_there_is_a_plane_even_if_nothing_changes(log):
    plane = animation.plane(log, NAMES)
    np.testing.assert_allclose(plane.axes @ plane.axes.T, np.eye(2), atol=1e-9)
    assert np.isfinite(plane.shares).all() and np.isfinite(plane.center).all()


def test_every_entry_of_every_feature_has_a_name():
    scales = json.loads((REPO / "configs" / "feature_scales.json").read_text())
    for task in features.TASKS:
        names = animation.entries(task)
        assert len(names) == len(set(names)) == len(scales[task])
    walker = animation.entries("walker")
    assert walker[0] == "torso height" and walker[-1] == "right foot ahead"
    assert animation.entries("point_mass")[-1] == "y at the end"


# One round


@pytest.fixture
def plane():
    return animation.plane(LOG, NAMES)


def test_a_round_shows_every_label_where_it_was_measured(plane):
    view = animation.view(LOG, 1, SETTINGS, plane)
    gaps = view.places[:, 0] - view.places[0, 0]
    assert np.abs(gaps) == pytest.approx([0, on_screen(4), on_screen(2)]) and gaps[1] * gaps[2] < 0
    assert view.favorite == 1 and view.after == 1
    assert np.isnan(animation.view(LOG, 2, SETTINGS, plane).places[2]).all()  # that one had no behavior


def test_the_ring_is_where_training_had_it(plane):
    first, second, third = (animation.view(LOG, i, SETTINGS, plane) for i in range(3))
    assert first.ring is None  # nobody had been measured yet
    # Around where the favorite was measured one round before, and not where it has gone since.
    np.testing.assert_allclose(third.ring, second.places[1])
    assert not np.allclose(third.ring, third.places[1]) and third.radius == 1.0 / 0.5


def test_there_is_no_ring_around_a_favorite_without_a_behavior(plane):
    log = [a_round(0, [0, 4, 2], spread=(NO_BEHAVIOR, 0.1, 0.1)), a_round(1, [0, 4, 2])]
    assert animation.view(log, 1, SETTINGS, plane).ring is None
    assert animation.view([LOG[0], {**LOG[1], "beta": 0.0}], 1, SETTINGS, plane).ring is None  # nor without the push


def test_the_verdicts_so_far_point_at_whom_the_judge_preferred(plane):
    assert len(animation.view(LOG, 0, SETTINGS, plane).verdicts) == 1  # the other answer could not be read
    view = animation.view(LOG, 1, SETTINGS, plane)
    first, second, draw = view.verdicts
    np.testing.assert_allclose([first.winner, first.loser], view.places[[1, 0]])
    np.testing.assert_allclose([second.winner, second.loser], view.places[[1, 0]])  # one vote of four is a loss
    assert [v.draw for v in view.verdicts] == [False, False, True]
    assert [v.now for v in view.verdicts] == [False, True, True]
    assert len(animation.view(LOG, 2, SETTINGS, plane).verdicts) == 3


def test_returns_are_shown_in_units_of_the_band(plane):
    view = animation.view(LOG, 0, SETTINGS, plane)
    assert view.returns.tolist() == pytest.approx([0, -1 / 6, -40 / 6])


def test_a_target_is_shown_for_the_labels_that_have_one(plane):
    view = animation.view(LOG, 1, SETTINGS, plane)
    assert list(view.targets) == [0]
    assert abs(view.targets[0][0] - view.places[0, 0]) == pytest.approx(on_screen(8))


def test_a_log_without_bins_or_targets_can_be_drawn_too(plane):
    bare = [{k: v for k, v in e.items() if k not in ("bins", "targets", "votes")} for e in LOG]
    assert animation.view(bare, 1, SETTINGS, plane).targets == {}
    assert animation.page(animation.view(bare, 1, SETTINGS, plane), plane, animation.limits(LOG, SETTINGS, plane),
                          animation.layout(3, (100, 100))).shape[2] == 3


def test_every_round_is_drawn_at_the_same_scale(plane):
    (left, right), (low, high) = animation.limits(LOG, SETTINGS, plane)
    assert right - left == pytest.approx(high - low)  # or the ring would not be round
    for i in range(3):
        view = animation.view(LOG, i, SETTINGS, plane)
        shown = view.places[np.isfinite(view.places).all(axis=1)]
        assert ((shown > [left, low]) & (shown < [right, high])).all()
        if view.ring is not None:
            assert view.ring[0] - view.radius > left and view.ring[1] + view.radius < high


def test_the_picture_holds_the_ring_the_labels_and_the_verdicts(plane):
    view, axes = animation.view(LOG, 1, SETTINGS, plane), Figure().subplots()
    animation.draw_space(axes, view, plane, animation.limits(LOG, SETTINGS, plane))
    ring, = (p for p in axes.patches if p.get_gid() == "ring")
    assert ring.get_radius() == 2.0 and ring.get_center() == pytest.approx(tuple(view.ring))
    numbers = {t.get_text(): t.xy for t in axes.texts if t.get_gid() == "label"}
    assert set(numbers) == {"0", "1", "2"} and numbers["2"] == pytest.approx(tuple(view.places[2]))
    assert sum(t.get_gid() == "verdict" for t in axes.texts) == 2
    assert sum(p.get_gid() == "draw" for p in axes.lines) == 1
    assert "entry 0" in axes.get_xlabel()


def test_the_picture_depends_on_the_log_alone(plane):
    before = json.dumps(LOG)
    draw = lambda log, i: animation.page(animation.view(log, i, SETTINGS, plane), plane,
                                         animation.limits(LOG, SETTINGS, plane), animation.layout(3, (190, 152)))
    first, again, other = draw(LOG, 1), draw(LOG, 1), draw(LOG, 2)
    assert first.dtype == np.uint8 and first.shape == (animation.HEIGHT, animation.WIDTH, 3)
    np.testing.assert_array_equal(first, again)
    assert (first != other).any() and json.dumps(LOG) == before


def test_what_happened_is_said_in_words(plane):
    assert "Label 1 replaces label 0" in (text := animation.event(LOG[0], SETTINGS)) and "4 of 4" in text
    assert "Label 1 holds" in animation.event(LOG[1], SETTINGS)
    by_return = animation.event(a_round(0, [0, 1, 2], installed=2, by="return"), SETTINGS)
    assert "Label 2 replaces label 0" in by_return and "return" in by_return


RESULT = {"stop": "confident", "acceptable": True, "rounds": 3, "favorite": 1, "J": 100.0, "z": [5.0, 1.0, 2.0, 3.0],
          "spread": 0.1, "slipped": False, "calls": 12}


@pytest.mark.parametrize("stop, said", [("confident", "confident"), ("budget", "judge's budget"),
                                        ("simulation budget", "simulation budget"), ("something new", "something new")])
def test_the_end_says_why_the_run_stopped(stop, said):
    text = animation.ending({**RESULT, "stop": stop})
    assert said in text and "after 3 rounds" in text and "below the band" not in text


def test_the_end_does_not_hide_a_failure():
    assert "below the band" in animation.ending({**RESULT, "slipped": True})
    # Inside the band and not acceptable is no contradiction, as one is about returns and the other about grades.
    text = animation.ending({**RESULT, "stop": "budget", "acceptable": False})
    assert "inside the band" in text and "grades are too low" in text and "no acceptable behavior" in text


def test_a_return_just_below_zero_has_no_sign(plane):
    log = [a_round(0, [0, 4, -2], J=[100.0, 99.99, 60.0])]
    assert "(+0.0 epsilon)" in animation.view(log, 0, SETTINGS, plane).captions[1][1]


# Where everything is on the page


@pytest.mark.parametrize("K", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("size", [(190, 190), (255, 170), (190, 152)])
def test_the_rollouts_stand_side_by_side_and_keep_their_shape(K, size):
    boxes = animation.layout(K, size)
    assert len(boxes) == K
    for a, box in enumerate(boxes):
        left, top, width, height = box
        assert width % 2 == height % 2 == 0 and width / height == pytest.approx(size[0] / size[1], rel=0.02)
        assert 0 <= left and left + width <= animation.SPLIT and 0 < top and top + height < animation.HEIGHT
        for x, y, w, h in boxes[:a]:
            assert left >= x + w or x >= left + width or top >= y + h or y >= top + height


def a_full_page(task, size, end, scale=None):
    """The longest texts that there can be: the names of the features, the captions and the sentence below."""
    names = sorted(animation.entries(task), key=len)
    longest = animation.Plane(np.zeros(4), np.eye(2, 4), np.array([0.6, 0.4]),
                              [f"+ {names[-1]}, - {names[-2]} (100% of what changes)"] * 2)
    log = [a_round(i, [0, 40, -20, 9], spread=(0.1,) * 4, J=[-1234.5, -2345.6, -3456.7, -4567.8], J_ref=1234.5,
                   votes={"1": 2, "2": 2, "3": 2}, bins=[bin] * 4) for i, bin in enumerate(animation.MEANS)]
    scale = scale or animation.limits(log, SETTINGS, longest)
    if end:
        result = {**RESULT, "acceptable": False, "slipped": True, "rounds": 100, "J": -1234.5, "J_ref": 1234.5}
        view = animation.last_view(log, result, SETTINGS, longest)
        return [animation.compose(view, longest, scale, animation.layout(1, size))]
    return [animation.compose(animation.view(log, i, SETTINGS, longest), longest, scale, animation.layout(4, size))
            for i in range(len(log))]


@pytest.mark.parametrize("end", [False, True])
@pytest.mark.parametrize("task, size", [("walker", (190, 190)), ("quadruped", (255, 170)), ("push_t", (190, 190)),
                                        ("xarm_reach", (190, 190)), ("point_mass", (190, 152))])
# The second scale once had ticks like -10.0, which pushed the name of the axis to the left.
@pytest.mark.parametrize("scale", [None, [(-9.1, 9.2), (-10.7, 7.6)]])
def test_no_text_is_cut_off_or_lies_on_another_one(task, size, end, scale):
    for figure in a_full_page(task, size, end, scale):
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        draw = canvas.get_renderer()
        parts = {t.get_text(): t.get_window_extent(draw) for t in figure.texts}
        parts |= {f"axes {i}": axes.get_tightbbox(draw) for i, axes in enumerate(figure.axes)}
        for name, box in parts.items():
            assert 0 <= box.x0 and box.x1 <= animation.WIDTH and 0 <= box.y0 and box.y1 <= animation.HEIGHT, name
        for (a, one), (b, other) in itertools.combinations(parts.items(), 2):
            assert not one.overlaps(other), (a, b)
        # Both halves stay on their side.
        assert all(box.x1 <= animation.SPLIT for name, box in parts.items() if box.x0 < animation.SPLIT), parts


# A whole video


def script():
    spec = importlib.util.spec_from_file_location("animate", REPO / "scripts" / "animate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_run_that_is_not_finished_is_refused(tmp_path):
    folder = made_up_run(tmp_path / "run", [[-1, 3, -3]] * 2, d=16)
    (folder / "result.json").unlink()
    with pytest.raises(ValueError, match="not finished"):
        animation.film(folder, tmp_path / "out.mp4", {}, seconds=1, fps=10, start_seed=0)


@pytest.fixture
def point_mass(tmp_path, monkeypatch):
    """A run of rounds.py on the point mass with everything in its folder. Nobody learns anything in it."""
    phase = a_phase(tmp_path, ["TB-FPO"], {"point_mass": None})
    small = {**phase.files.plan["tasks"]["point_mass"]["learners"]["fpopp"], "num_envs": 8, "batch_size": 8,
             "num_minibatches": 1}
    cells = {**phase.files.plan["tasks"], "point_mass": {"learners": {"fpopp": small}}}
    files = phase.files._replace(plan={**phase.files.plan, "tasks": cells})
    phase, job = phase._replace(files=files), trials.jobs(phase.config)[0]
    folder = tmp_path / "point mass"
    folder.mkdir()
    (folder / "config.yaml").write_text(yaml.safe_dump(trials.described(phase, job)))
    run = rounds.prepare(files, "point_mass", None, 0, folder)
    a_round = run.round_steps
    run.settings = dataclasses.replace(run.settings, simulation_budget=2 * a_round + run.closing_steps + run.last_steps)
    monkeypatch.setattr(run.trainer, "iterate", lambda state, shares, push: state)

    def evaluate(state, key, episodes, labels):
        K = run.settings.K
        z = np.arange(K)[:, None] * np.ones((K, 16))
        return rounds.Measured(np.full(len(labels), 200.0), np.full(len(labels), 0.1), z[list(labels)],
                               np.full(len(labels), 0.1), [None] * len(labels))
    run.evaluate, run.clip = evaluate, lambda state, k, measured: rounds.Clip(k / 4)
    assert run.run()["rounds"] == 2
    return folder


def test_a_finished_run_becomes_one_video_with_a_part_per_round_and_one_for_the_end(point_mass, monkeypatch):
    monkeypatch.setattr("sys.argv", ["animate.py", str(point_mass), "--seconds", "0.2", "--fps", "10"])
    script().main()
    # Not with mediapy, which reads with an option that ffmpeg 9 does not have any more.
    made = str(point_mass / "animation.mp4")
    read = ["ffmpeg", "-v", "error", "-i", made, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    video = np.frombuffer(subprocess.run(read, check=True, capture_output=True).stdout, np.uint8)
    video = video.reshape(-1, animation.HEIGHT, animation.WIDTH, 3)
    assert len(video) == (2 + 1) * 2
    boxes = animation.layout(4, (190, 152))
    parts = np.asarray(video, int).reshape(3, 2, *video.shape[1:])
    for left, top, width, height in boxes:
        # Every label has a picture in it, and the ones that stood still do not matter.
        assert parts[0, 0, top : top + height, left : left + width].std() > 5
    assert np.abs(parts[0, 0] - parts[1, 0]).max() > 50 and np.abs(parts[1, 0] - parts[2, 0]).max() > 50
