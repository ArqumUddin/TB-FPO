"""A whole run of the method: how a round is planned and decided, that a killed run goes on as if nothing had
happened, and that a hidden preference is found on a task small enough to learn."""

import dataclasses
import itertools
import json
import math
import os
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from tb_fpo import census, features, fpopp, gate, judge, rounds, schedule, spacing, strips
from test_spacing import LEARNER, WAYS, TwoWays, pays

NO_BEHAVIOR = math.inf
S = rounds.Settings(
    K=4, epsilon=2.0, delta=1.0, rho_min=1.0, rho_max=6.0, e_max=20.0, I_e=2, I_s=1, I_final=2, N_land=2, N_eval=4,
    M=4, tries=1, n0=4.0, alpha=0.25, w_max=0.75, n_reset=3, Q=400, c_stop=0.75, y_stop=0.5, eta_max=0.8, L_min=4,
    strength=1.0, means_rate=0.2, recycle_noise=0.1, simulation_budget=10**9)


class Fixed(judge.Judge):
    """Gives every rival the same number of votes out of four, and every favorite the same grade."""

    def __init__(self, votes=0, grade=0.5):
        super().__init__()
        self.votes, self.fixed_grade, self.asked = votes, grade, itertools.count()

    def _compare(self, first, second):
        if self.votes is None:
            raise judge.Unreadable
        m = next(self.asked) % 4  # `vote` shows the rival first, second, first, second
        return m % 2 if m < self.votes else 1 - m % 2

    def _grade(self, clip):
        if self.fixed_grade is None:
            raise judge.Unreadable
        return self.fixed_grade


def at(*positions):
    """Behaviors along one line. Each is as far from 0 as its number says."""
    return np.array([[float(x)] * 3 for x in positions])


def standing(**changes):
    return rounds.first(K=4, d=3)._replace(z=at(0, 3, -3, 6), spread=np.zeros(4), J_ref=100.0, **changes)


def decide(before, J, z=at(0, 3, -3, 6), spread=np.zeros(4), judge=None, s=S, utility=lambda k: 0.5):
    return rounds.decide(before, np.array(J, float), z, np.array(spread), lambda k: clip(utility(k)),
                         judge or Fixed(), s)


def clip(utility):
    return judge.Clip(utility)


def plan(before, s=S):
    return rounds.plan(before, s, np.random.default_rng(0))


# Planning a round


def test_the_first_round_is_wide_open_with_equal_shares_and_no_targets():
    planned = plan(rounds.first(K=4, d=3))
    assert (planned.c, planned.x, planned.rho, planned.beta) == (0.0, 1.0, S.rho_max, S.e_max / 3)
    assert planned.beta_epsilon == S.epsilon / 3
    np.testing.assert_allclose(planned.w, 0.25)
    assert np.isnan(planned.targets).all()


def test_what_the_round_runs_with_follows_the_counter_and_the_grade():
    planned = plan(standing(n=12.0, ybar=0.9, favorite=2))
    assert planned.c == 0.75 and planned.x == 0.25
    assert planned.rho == schedule.radius(0.25, 1.0, 6.0)
    assert planned.beta == schedule.weight(0.25, 2.0, 20.0, 4)
    np.testing.assert_allclose(planned.w, schedule.shares(0.75, 4, 0.75, favorite=2))


def history(scale=1.0, L=12):
    """Verdicts that all say the same: upward along the first entry is better."""
    gaps = scale * np.random.default_rng(0).normal(size=(L, 3))
    return {"gaps": tuple(gaps), "y": tuple((gaps[:, 0] > 0).astype(float))}


def test_past_verdicts_send_the_challengers_except_for_the_scout():
    planned = plan(standing(favorite=1, **history()))
    assert planned.direction.eta > 0 and planned.direction.g[0] > 0.7
    directed = np.isfinite(planned.targets).all(axis=1)
    assert directed.tolist() == [True, False, True, False]
    np.testing.assert_allclose(census.distance(planned.targets[directed], at(3)[0]), planned.rho)


@pytest.mark.parametrize("scale", [0.01, 100.0])
def test_one_regularization_means_the_same_in_the_units_of_every_task(scale):
    one = plan(standing(**history()))
    s = dataclasses.replace(S, delta=scale * S.delta, rho_min=scale * S.rho_min, rho_max=scale * S.rho_max)
    other = plan(standing(**history(scale))._replace(z=scale * at(0, 3, -3, 6)), s)
    np.testing.assert_allclose(other.direction.g, one.direction.g, rtol=1e-4)
    assert np.linalg.norm(other.direction.g) == pytest.approx(1)
    assert other.direction[1:] == one.direction[1:]
    # The targets are in the units of z again.
    np.testing.assert_allclose(other.targets, scale * one.targets, rtol=1e-4)


def test_around_a_favorite_without_a_behavior_there_is_neither_a_ring_nor_a_target():
    before = standing(**history())._replace(spread=np.array([NO_BEHAVIOR, 0, 0, 0]))
    planned = plan(before)
    assert planned.direction.eta > 0  # the verdicts do point somewhere, only from where is not known
    assert np.isnan(planned.targets).all()
    push = spacing.explore(before.z, before.spread, 0, planned.rho, planned.beta, planned.beta_epsilon, planned.targets)
    nobody_near = push._replace(means=jnp.full_like(push.means, jnp.inf))
    np.testing.assert_array_equal(spacing.charge(jnp.asarray(at(0, 5, 50), jnp.float32), 1, nobody_near), 0)


# Deciding a round


def test_return_installs_without_the_judge():
    asked = Fixed(votes=4)
    after, entry = decide(standing(n=8.0), [100, 101, 103, 102.5], judge=asked)
    assert after.favorite == entry["installed"] == 2 and entry["by"] == "return"
    assert entry["votes"] == {} and asked.calls == 1  # the grade
    assert after.J_ref == 103
    assert after.n == pytest.approx(8 * schedule.retention(3.0, S.rho_max))


def test_the_judge_installs_the_rival_with_the_most_votes():
    after, entry = decide(standing(), [100, 101, 100, 90], utility=lambda k: [0.5, 0.1, 0.9, 1.0][k],
                          judge=judge.SimulatedJudge(1.0, 0))
    assert entry["bins"] == ["favorite", "rival", "rival", "behind"]
    assert entry["votes"] == {1: 0, 2: 4} and entry["calls"] == 9
    assert after.favorite == 2 and entry["by"] == "judge"
    # The one that replaced it is graded, and what was learned is kept.
    assert entry["y"] == 0.9 and after.ybar == pytest.approx(S.alpha * 0.9)
    assert after.y == (0.0, 1.0)
    np.testing.assert_allclose(after.gaps, [[3.0] * 3, [-3.0] * 3])


def test_every_verdict_is_kept_with_what_the_judge_could_not_see():
    _, entry = decide(standing(), [100, 101, 100, 90], utility=lambda k: [0.5, 0.1, 0.9, 1.0][k],
                      judge=judge.SimulatedJudge(1.0, 0), spread=[0, 0, 0.2, 0])
    both = {"favorite": 0, "D": 3.0, "utility_of_favorite": 0.5}
    assert sorted(entry["verdicts"], key=lambda v: v["rival"]) == [
        {"rival": 1, "votes": 0, "utility_of_rival": 0.1, **both},
        {"rival": 2, "votes": 4, "utility_of_rival": 0.9, **both}]
    _, entry = decide(standing(), [100, 101, 100, 90], judge=Fixed(votes=None))
    assert entry["verdicts"] == []  # an answer that could not be read is none


@pytest.mark.parametrize("liked, wanted", [(0.9, True), (S.y_stop, True), (0.4, False), (math.nan, None)])
def test_the_log_says_whether_the_favorite_that_a_round_leaves_is_the_wanted_one(liked, wanted):
    utility = lambda k: [0.1, liked, 0.1, 0.1][k]
    _, entry = decide(standing(), [100, 103, 90, 90], utility=utility)
    assert entry["installed"] == 1 and entry["favorite_is_wanted"] is wanted
    _, entry = decide(standing(), [100, 90, 90, 90], utility=utility)
    assert entry["favorite_is_wanted"] is False


def test_one_of_several_rivals_that_do_the_same_is_enough_for_the_judge():
    _, entry = decide(standing(), [100, 100, 101, 100], z=at(0, 3, 3.2, -3))
    assert entry["clusters"] == [[2, 1], [3]] and list(entry["votes"]) == [2, 3]


def test_a_slipped_favorite_is_replaced_by_return():
    after, entry = decide(standing(), [90, 99, 100, 80])
    assert after.favorite == 2 and entry["by"] == "return" and entry["votes"] == {}


def test_a_label_without_a_behavior_can_be_installed_by_return_and_by_nothing_else():
    spread = [0, NO_BEHAVIOR, 0, 0]
    after, entry = decide(standing(n=8.0), [100, 103, 90, 90], z=at(0, 0, -3, 6), spread=spread)
    assert after.favorite == 1 and entry["by"] == "return"
    assert after.n == 0  # nobody knows how far that was
    _, entry = decide(standing(), [100, 100, 90, 90], z=at(3, 0, -3, 6), spread=spread, judge=Fixed(votes=4))
    assert entry["bins"][1] == "mixed" and entry["votes"] == {} and entry["installed"] is None
    assert 1 not in entry["held"]


def test_a_comparison_with_a_favorite_without_a_behavior_teaches_no_direction():
    after, entry = decide(standing(), [100, 100, 90, 90], spread=[NO_BEHAVIOR, 0, 0, 0], judge=Fixed(votes=1))
    assert entry["votes"] == {1: 1} and entry["realized_radius"] is None
    assert plan(after._replace(**{k: v * 9 for k, v in (("gaps", after.gaps), ("y", after.y))})).direction.eta == 0


@pytest.mark.parametrize("J_favorite", [100, 90, math.nan])
def test_the_favorite_holds_when_every_label_drops_out(J_favorite):
    asked = Fixed(votes=4)
    after, entry = decide(standing(n=2.0), [J_favorite, 80, math.nan, 100], spread=[0, 0, 0, 5], judge=asked)
    assert entry["bins"] == ["favorite", "behind", "behind", "mixed"]
    assert after.favorite == 0 and after.n == 3 and after.J_ref == 100
    assert asked.calls == 1 and after.y == ()


def test_draws_keep_the_favorite_and_point_nowhere():
    before = standing()
    for _ in range(5):
        before, entry = decide(before, [100, 100, 100, 100], judge=Fixed(votes=2))
        assert entry["votes"] == {1: 2, 2: 2, 3: 2} and entry["installed"] is None
    assert before.n == 5 and len(before.y) == 15
    assert plan(before).direction.eta == 0 and np.isnan(plan(before).targets).all()


def test_a_round_in_which_no_answer_could_be_read_proves_nothing():
    before = standing(n=2.0, ybar=0.4)
    after, entry = decide(before, [100, 100, 100, 100], judge=Fixed(votes=None, grade=None))
    assert entry["votes"] == {1: None, 2: None, 3: None} and entry["calls"] == 4
    assert after.n == 2 and after.y == () and after.gaps == ()
    assert after.ybar == 0.4 and entry["y"] is None


def test_one_readable_verdict_is_a_test_that_the_favorite_survived():
    class Once(Fixed):
        def _compare(self, first, second):
            if self.calls > 4:
                raise judge.Unreadable
            return super()._compare(first, second)
    after, entry = decide(standing(n=2.0), [100, 102, 101, 100], judge=Once(votes=1))
    assert entry["votes"] == {1: 1, 2: None, 3: None}
    assert after.n == 3 and after.y == (0.25,) and len(after.gaps) == 1


def behind(*returns, s=S, before=None):
    """What label 1 is told after it was Behind with these returns, one per round."""
    before, recycled = before or standing(), []
    for J in returns:
        before, entry = decide(before, [100, J, 99, 99], s=s)
        recycled.append(1 in entry["recycled"])
    return before, recycled


def test_a_challenger_that_stays_behind_without_gaining_is_recycled():
    after, recycled = behind(50, 51, 51)
    assert recycled == [False, False, True]
    # Nobody has seen yet what it does with its new embedding, and its patience starts anew.
    assert after.spread[1] == NO_BEHAVIOR and np.isfinite(np.delete(after.spread, 1)).all()
    assert behind(50, 50, before=after)[1] == [False, False]


def test_a_challenger_that_still_gains_is_left_alone():
    assert behind(50, 51, 53, 55, 57)[1] == [False] * 5
    # Only its last rounds count, so it is recycled once it has stopped.
    assert behind(50, 51, 53, 53, 53)[1] == [False, False, False, True, False]


def test_a_round_out_of_the_behind_bin_ends_the_count():
    assert behind(50, 50, 100, 50, 50)[1] == [False] * 5


def test_a_challenger_with_broken_physics_is_recycled_too():
    assert behind(50, math.nan, math.nan)[1] == [False, False, True]


def test_the_labels_held_are_those_of_one_behavior_that_earn_as_much_as_the_best():
    _, entry = decide(standing(), [100, 100, 103, 101.5], z=at(0, 0.1, 3, 6), spread=[0, 0, 0, 0.6])
    # The stand-in is now 103, and label 3 changes between behaviors.
    assert entry["installed"] == 2 and entry["held"] == [2]
    _, entry = decide(standing(), [100, 100, 101, 90], z=at(0, 0.01, 3, 6))
    assert entry["held"] == [0, 1, 2] and entry["behaviors"] == 2
    assert entry["vendi"] == pytest.approx(math.exp(-(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))), abs=0.05)
    assert entry["realized_radius"] == 6


def test_the_vendi_score_counts_behaviors():
    same, apart = np.zeros((4, 3)), np.eye(4) * 100
    assert rounds.vendi(same, 0.5) == pytest.approx(1)
    assert rounds.vendi(apart, 0.5) == pytest.approx(4)
    assert rounds.vendi(np.repeat(apart[:2], 2, axis=0), 0.5) == pytest.approx(2)
    assert rounds.vendi(same[:0], 0.5) == 0
    # Two items of similarity s have the eigenvalues (1 + s) / 2 and (1 - s) / 2.
    s = math.exp(-2)
    expected = math.exp(-sum(p * math.log(p) for p in ((1 + s) / 2, (1 - s) / 2)))
    assert rounds.vendi(at(0, 1), 0.5) == pytest.approx(expected)


def invented(rng, s=S, d=3):
    """Measurements that no simulator has seen: close returns, and now and then a label that broke."""
    J = 100 + rng.normal(0, 2, s.K)
    J[rng.random(s.K) < 0.03] = math.nan
    return J, rng.normal(0, 2, (s.K, d)), rng.choice([0.1, 0.4, 0.9, NO_BEHAVIOR], s.K, p=[0.5, 0.3, 0.1, 0.1])


def invented_run(seed, asked, s=S, length=25):
    """Yields what stood before, what was measured, and the log entry of every round."""
    rng, before = np.random.default_rng(seed), rounds.first(s.K, 3)
    for i in range(length):
        if not judge.round_fits(asked.calls, s.K, s.M, s.Q, s.tries):
            return
        planned, measured = rounds.plan(before, s, np.random.default_rng([seed, i])), invented(rng, s)
        after, entry = rounds.decide(before, *measured, lambda k: clip(rng.random()), asked, s)
        yield before, planned, measured, after, entry
        before = after


def test_no_switch_ever_goes_below_the_best_return_of_any_favorite_minus_epsilon():
    # Proposition 2 over whole runs, with the best return worked out here and not by the gate.
    switches = {"return": 0, "judge": 0}
    for seed in range(60):
        best = -math.inf
        for before, _, (J, _, _), after, entry in invented_run(seed, judge.SimulatedJudge(0.6, seed)):
            best = max(best, J[before.favorite]) if np.isfinite(J[before.favorite]) else best
            assert (after.favorite != before.favorite) == (entry["by"] is not None)
            if entry["by"]:
                assert J[after.favorite] >= best - S.epsilon
                best = max(best, J[after.favorite])
                switches[entry["by"]] += 1
            assert after.J_ref == best
    assert min(switches.values()) > 30  # both kinds of switch were really tried


@pytest.mark.parametrize("route", ["return", "judge"])
def test_a_switch_that_breaks_the_proposition_stops_the_run(route, monkeypatch):
    # Whoever picked the label, a fault there must not go unnoticed.
    if route == "return":
        monkeypatch.setattr(gate, "installed_by_return", lambda *args: 3)
    else:
        monkeypatch.setattr(rounds, "winner", lambda *args: 3)
    with pytest.raises(RuntimeError, match="Proposition 2"):
        decide(standing(), [100, 100, 100, 50])


class Hard(Fixed):
    """Needs every one of its tries for every question, like a model whose replies are hard to read."""

    def __init__(self, tries):
        super().__init__(votes=2)
        self.tries = tries

    def compare(self, first, second):
        self.calls += self.tries - 1
        return super().compare(first, second)

    def grade(self, clip):
        self.calls += self.tries - 1
        return super().grade(clip)


@pytest.mark.parametrize("tries", [1, 2])
def test_a_run_never_asks_more_than_its_budget(tries):
    s = dataclasses.replace(S, Q=100, tries=tries)
    for seed in range(10):
        asked, spent = Hard(tries), 0
        for *_, entry in invented_run(seed, asked, s, length=100):
            spent += entry["calls"]
            assert asked.calls == spent <= s.Q
        assert spent > s.Q - tries * 13  # it stopped because of the budget


# The training part

SMALL = dataclasses.replace(LEARNER, labels=3, num_envs=8, batch_size=8, num_minibatches=1, num_updates=1)
SHORT = dataclasses.replace(S, K=3, Q=10**6, n_reset=1, c_stop=0.99)


class Killed(BaseException):
    """Like a signal, it is not an error that anybody would handle."""


def make_trainer(config):
    bonus = spacing.Bonus(features.Snapshots(2, 10), jnp.ones(2), config.labels, inform_critic=True)
    return fpopp.Trainer(features.Recorder(TwoWays(), lambda data: data), config, bonus)


@pytest.fixture(scope="module")
def trainer():
    return make_trainer(SMALL)


def leaves(tree):
    return [np.asarray(x) for x in jax.tree.leaves(tree)]


def same(a, b):
    return all(np.array_equal(x, y, equal_nan=x.dtype.kind == "f") for x, y in zip(leaves(a), leaves(b), strict=True))


def test_recycling_copies_both_embeddings_of_the_favorite_and_nothing_else(trainer):
    before = trainer.iterate(trainer.start(0), push=spacing.explore(at(0, 1, 2)[:, :2], np.zeros(3), 0, 1.0, 1.0, 0.1))
    after = rounds.recycle(before, [2], favorite=1, noise=0.01, key=jax.random.PRNGKey(0))
    for table in ("policy_label", "critic_label"):
        old, new = np.asarray(before.params[table]), np.asarray(after.params[table])
        np.testing.assert_array_equal(new[:2], old[:2])
        assert 0 < np.abs(new[2] - old[1]).max() < 0.05 < np.abs(new[2] - old[2]).max()
    assert same({k: v for k, v in before.params.items() if not k.endswith("label")},
                {k: v for k, v in after.params.items() if not k.endswith("label")})
    assert same(before._replace(params=None), after._replace(params=None))  # also the optimizer
    assert same(before, rounds.recycle(before, [], 1, 0.01, jax.random.PRNGKey(0)))


def test_a_stalled_challenger_starts_again_from_the_favorite_that_was_just_installed(trainer, budget, tmp_path,
                                                                                   monkeypatch):
    calls, copy = [], rounds.recycle
    monkeypatch.setattr(rounds, "recycle", lambda *args: calls.append(args[1:3]) or copy(*args))
    make_run(trainer, tmp_path, budget).run()
    log = log_of(tmp_path)
    assert calls == [(e["recycled"], e["favorite"] if e["installed"] is None else e["installed"]) for e in log]
    assert any(e["recycled"] and e["installed"] is not None for e in log)


def scattered(state, key, episodes, labels):
    """Invented measurements that depend on every bit of the policy and on the key. They show any
    difference between two runs, without the cost of an evaluation."""
    bits = b"".join(x.tobytes() for x in leaves((state.params, key)))
    rng = np.random.default_rng(list(bits[::7]) + [episodes])
    z = rng.normal(0, 2, (len(labels), 2))
    return rounds.Measured(100 + rng.normal(0, 1.2, len(labels)), np.full(len(labels), 0.1), z,
                           np.full(len(labels), 0.1), [None] * len(labels))


def make_run(trainer, folder, s=SHORT, asked=None, evaluate=scattered, seed=0):
    folder.mkdir(exist_ok=True)
    show = lambda state, k, measured: clip(float(np.clip(0.5 + measured.z[k, 0] / 8, 0, 1)))
    return rounds.Run(trainer, evaluate, show, asked or judge.SimulatedJudge(0.8, 5), s, seed, folder)


ROUNDS = 5


@pytest.fixture(scope="module")
def budget(trainer):
    """Settings that let the run end after a few rounds, with its closing stage."""
    cost = 3 * SMALL.steps_per_iteration + 3 * 6 * 10
    closing = 2 * SMALL.steps_per_iteration + 4 * 10
    return dataclasses.replace(SHORT, y_stop=0.0, simulation_budget=ROUNDS * cost + closing)


@pytest.fixture
def watched(trainer, monkeypatch):
    """What every training iteration was called with."""
    seen, iterate = [], trainer.iterate
    monkeypatch.setattr(trainer, "iterate", lambda *args: seen.append(args) or iterate(*args))
    return seen


def log_of(folder):
    entries = [json.loads(line) for line in (folder / "rounds.jsonl").read_text().splitlines()]
    return [{k: v for k, v in e.items() if k != "seconds"} for e in entries]


@pytest.fixture(scope="module")
def uninterrupted(trainer, budget, tmp_path_factory):
    folder = tmp_path_factory.mktemp("uninterrupted")
    run = make_run(trainer, folder, budget)
    return run, run.run(), log_of(folder)


def test_a_round_starts_only_if_it_and_the_closing_stage_fit_the_simulation_budget(uninterrupted, trainer, budget,
                                                                                  tmp_path):
    _, result, log = uninterrupted
    assert len(log) == result["rounds"] == ROUNDS and result["stop"] == log[-1]["stop"] == "simulation budget"
    assert [e["stop"] for e in log[:-1]] == [None] * (ROUNDS - 1)
    assert result["steps"] == budget.simulation_budget
    less = dataclasses.replace(budget, simulation_budget=budget.simulation_budget - 1)
    run = make_run(trainer, tmp_path, less)
    run.standing = run.standing._replace(round=ROUNDS - 1)
    assert run.end().reason == "simulation budget"


def test_the_log_is_enough_to_redo_every_decision(uninterrupted):
    run, result, log = uninterrupted
    written = json.loads((run.folder / "settings.json").read_text())
    seed, s, before = written.pop("seed"), rounds.Settings(**written), rounds.first(3, 2)
    for i, e in enumerate(log):
        planned = rounds.plan(before, s, np.random.default_rng([seed, i]))
        assert (planned.c, planned.x, planned.rho, planned.beta) == (e["c"], e["x"], e["rho"], e["beta"])
        assert planned.w.tolist() == e["w"] and planned.direction.eta == e["eta"]
        assert e["favorite"] == before.favorite and e["round"] == i

        class Written(judge.Judge):
            """Gives the answers that are in the log."""
            answers = iter([m % 2 if m < v else 1 - m % 2 for v in e["votes"].values() for m in range(4)])

            def _compare(self, first, second):
                return next(self.answers)

            def _grade(self, clip):
                return e["y"]
        before, again = rounds.decide(before, np.array(e["J"]), np.array(e["z"]), np.array(e["spread"]),
                                      lambda k: clip(e["utility"][str(k)]), Written(), s)
        assert json.loads(rounds._line(again)) == {k: e[k] for k in again}
    assert sum(len(e["votes"]) for e in log) == len(before.y) > 3 and before.favorite == result["favorite"]
    assert any(e["recycled"] for e in log) and any(e["installed"] is not None for e in log)


def killing(call, at):
    """`call`, but the run is killed when it is called for the given time."""
    count = itertools.count(1)

    def wrapped(*args, **kwargs):
        if next(count) == at:
            raise Killed
        return call(*args, **kwargs)
    return wrapped


def killed_while_exploring(patch, asked, trainer):
    patch.setattr(trainer, "iterate", killing(trainer.iterate, 3 * 3 + 2))


def killed_after_the_judges_answers(patch, asked, trainer):
    patch.setattr(asked, "grade", killing(asked.grade, 4))


def killed_before_the_checkpoint(patch, asked, trainer):
    # The log already has the line of the round that is lost. Every round saves its policy and then the checkpoint.
    patch.setattr(rounds, "save", killing(rounds.save, 2 * 4))


def killed_while_writing_the_checkpoint(patch, asked, trainer):
    def half(content, file):
        file.write(b"half a pickle")
        file.flush()
    patch.setattr(rounds.pickle, "dump", killing_after(half, rounds.pickle.dump, 2 * 4))


def killing_after(last, call, at):
    count = itertools.count(1)

    def wrapped(*args):
        if next(count) == at:
            last(*args)
            raise Killed
        return call(*args)
    return wrapped


def killed_while_writing_the_first_checkpoint(patch, asked, trainer):
    patch.setattr(rounds.os, "replace", killing(os.replace, 2))


def killed_in_the_closing_stage(patch, asked, trainer):
    patch.setattr(trainer, "iterate", killing(trainer.iterate, 3 * ROUNDS + 2))


@pytest.mark.parametrize("kill", [
    killed_while_exploring, killed_after_the_judges_answers, killed_before_the_checkpoint,
    killed_while_writing_the_checkpoint, killed_while_writing_the_first_checkpoint, killed_in_the_closing_stage],
    ids=lambda f: f.__name__)
def test_a_killed_run_ends_exactly_like_one_that_was_not(kill, trainer, budget, uninterrupted, tmp_path, monkeypatch):
    whole, result, log = uninterrupted
    with monkeypatch.context() as patch:
        asked = judge.SimulatedJudge(0.8, 5)
        kill(patch, asked, trainer)
        with pytest.raises(Killed):
            make_run(trainer, tmp_path, budget, asked).run()
    assert log[3]["votes"]  # the judge had been asked in the round that most of them lose
    if kill is not killed_in_the_closing_stage:
        with open(tmp_path / "rounds.jsonl", "a") as f:
            f.write('{"round": 7, "J": [1')  # and the kill came in the middle of a line
    run = make_run(trainer, tmp_path, budget, judge.SimulatedJudge(0.8, 5))
    assert run.run() == result
    assert log_of(tmp_path) == log
    assert run.standing.y == whole.standing.y and run.judge.calls == whole.judge.calls
    assert same(run.state, whole.state)


def test_the_log_says_how_far_every_round_really_searched(uninterrupted):
    *_, log = uninterrupted
    for e in log:
        for measured, radius in ((e["landed"], e["landed"]["realized_radius"]), (e, e["realized_radius"])):
            z = np.array(measured["z"])
            assert radius == pytest.approx(max(census.distance(z, z[e["favorite"]])))


def test_the_log_says_how_well_the_direction_points_to_the_wanted_behavior(trainer, budget, tmp_path):
    wanted = np.array([5.0, 1.0])
    run = make_run(trainer, tmp_path, budget)
    run.wanted = wanted
    run.run()
    log = log_of(tmp_path)
    assert log[0]["cosine"] is None  # no verdict yet, so no direction
    for before, e in zip(log, log[1:]):
        way, g = wanted - np.array(before["z"][e["favorite"]]), np.array(e["g"])
        assert e["cosine"] == (pytest.approx(way @ g / np.linalg.norm(way)) if g.any() else None)
    assert any(e["cosine"] for e in log)


def test_from_a_favorite_without_a_behavior_there_is_no_way_to_the_wanted_one(trainer, budget, tmp_path):
    def evaluate(*args):
        return scattered(*args)._replace(spread=np.full(len(args[3]), NO_BEHAVIOR))
    run = make_run(trainer, tmp_path, budget, evaluate=evaluate)
    run.wanted = np.array([5.0, 1.0])
    run.round()
    entry = run.round()
    assert entry["cosine"] is None and entry["realized_radius"] is entry["landed"]["realized_radius"] is None


def test_without_a_known_place_for_the_wanted_behavior_the_log_has_no_cosine(uninterrupted):
    *_, log = uninterrupted
    assert all(e["cosine"] is None for e in log) and any(np.any(e["g"]) for e in log)


def test_the_policy_of_every_round_is_kept_as_it_was_measured(watched, trainer, budget, tmp_path):
    make_run(trainer, tmp_path, budget).run()
    log, each = log_of(tmp_path), S.I_e + S.I_s
    for e, following in zip(log, watched[each::each]):
        kept, after = rounds.load(tmp_path / f"policy_{e['round']:03}.pkl"), following[0].params
        assert set(kept["params"]) == {"policy", "policy_label"} and same(kept["params"]["policy"], after["policy"])
        others = [k for k in range(3) if k not in e["recycled"]]
        moved = np.abs(kept["params"]["policy_label"] - np.asarray(after["policy_label"])).max(axis=1)
        assert (moved[others] == 0).all() and (moved[e["recycled"]] > 0).all()
        assert kept["label"] == (e["favorite"] if e["installed"] is None else e["installed"])


def test_a_finished_run_is_not_run_again(uninterrupted, trainer, budget):
    whole, result, _ = uninterrupted
    again = make_run(trainer, whole.folder, budget, Fixed())
    assert again.run() == result and again.judge.calls == whole.judge.calls


def test_a_run_does_not_go_on_with_other_settings(uninterrupted, trainer, budget):
    with pytest.raises(ValueError, match="alpha"):
        make_run(trainer, uninterrupted[0].folder, dataclasses.replace(budget, alpha=0.5))
    with pytest.raises(ValueError, match="seed"):
        make_run(trainer, uninterrupted[0].folder, budget, seed=1)


@pytest.mark.parametrize("tries, worst", [(1, 9), (2, 18)])
def test_a_judge_that_has_spent_more_than_the_checkpoint_says_still_keeps_to_the_budget(tries, worst, trainer,
                                                                                       tmp_path):
    # A VLM counts what it asked in a round that was killed, as that was paid for.
    asked = Fixed()
    run = make_run(trainer, tmp_path, dataclasses.replace(SHORT, Q=100, tries=tries), asked)
    asked.calls = 100 - worst
    assert run.end() is None
    asked.calls += 1
    assert run.end() == ("budget", False)


def test_a_round_explores_at_the_scheduled_weight_and_settles_at_the_lowest(watched, trainer, budget, tmp_path):
    make_run(trainer, tmp_path, budget).run()
    log, each = log_of(tmp_path), S.I_e + S.I_s
    for i, e in enumerate(log):
        calls, others = watched[i * each : (i + 1) * each], [k for k in range(3) if k != e["favorite"]]
        assert all(np.asarray(shares).tolist() == e["w"] for _, shares, _ in calls)
        for _, _, push in calls[: S.I_e]:
            np.testing.assert_allclose(push.weight, [e["beta" if k in others else "beta_epsilon"] for k in range(3)])
            assert push.favorite == e["favorite"] and float(push.h) == pytest.approx(e["rho"] / 2)
            if i:  # the ring is around what the favorite did when it was last measured
                ring = log[i - 1]["z"][e["favorite"]]
                np.testing.assert_allclose(np.asarray(push.center)[others],
                                           [e["targets"].get(str(k), ring) for k in others], rtol=1e-5)
        for _, _, push in calls[S.I_e :]:
            np.testing.assert_allclose(push.weight, e["beta_epsilon"])
            np.testing.assert_allclose(np.asarray(push.center)[others], np.array(e["landed"]["z"])[others], rtol=1e-5)
            assert (push.radius == 0).all() and (push.crowd == 0).all()


def test_a_judge_that_sends_questions_more_often_than_the_budget_counts_is_refused(trainer, tmp_path):
    with pytest.raises(ValueError, match="3 times"):
        make_run(trainer, tmp_path, dataclasses.replace(SHORT, tries=2), Hard(3))


def test_in_the_closing_stage_every_robot_follows_the_favorite_and_nothing_is_charged(watched, trainer, budget,
                                                                                    tmp_path):
    run = make_run(trainer, tmp_path, budget)
    result = run.run()
    for state, shares, push in watched[-S.I_final :]:
        assert (np.asarray(state.label) == result["favorite"]).all()
        assert shares.tolist() == np.eye(3)[result["favorite"]].tolist() and (push.weight == 0).all()
    assert (watched[-S.I_final - 1][2].weight > 0).all()
    policy = rounds.load(tmp_path / "policy.pkl")
    assert policy["label"] == result["favorite"] and same(policy["params"], run.state.params)


@pytest.mark.parametrize("J, slipped", [(1.0, True), (math.nan, True), (500.0, False)])
def test_the_result_says_if_the_favorite_ended_below_the_band(J, slipped, trainer, budget, tmp_path):
    def evaluate(state, key, episodes, labels):
        measured = scattered(state, key, episodes, labels)
        return measured._replace(J=np.array([J])) if len(labels) == 1 else measured  # the last one
    result = make_run(trainer, tmp_path, budget, evaluate=evaluate).run()
    assert result["slipped"] is slipped and result["acceptable"]


def test_a_run_that_found_nothing_acceptable_says_so_and_has_no_closing_stage(trainer, budget, tmp_path):
    run = make_run(trainer, tmp_path, dataclasses.replace(budget, y_stop=1.0))
    result = run.run()
    assert result["acceptable"] is False and result["stop"] == "simulation budget"
    assert result["favorite"] == run.standing.favorite and result["ybar"] == run.standing.ybar < 1
    assert result["steps"] == budget.simulation_budget - 2 * SMALL.steps_per_iteration


# Whether it works


# Made for speed. With LEARNER the labels take hundreds of iterations to move apart, as in test_spacing. This learner
# does not hold still: with its wide clip range the favorite wandered to the other way on 19 of 24 seeds without any
# push, and on 23 with it. The judge got to install the wanted way on seeds 0, 1, 2 and 4 of 0 to 5, and only 0 and 1
# still had it inside the band after the closing stage. So this shows that the parts of the loop work together. It is
# no evidence that the push finds new ways, nor that it drags the favorite along.
QUICK = dataclasses.replace(
    LEARNER, flow=dataclasses.replace(LEARNER.flow, flow_steps=5), num_pairs=4, learning_rate=5e-3, num_envs=64,
    num_minibatches=4, num_updates=4, limits=dataclasses.replace(LEARNER.limits, clip=0.1), label_dim=128)


def test_a_hidden_preference_for_the_way_that_learning_alone_does_not_take_is_found_and_installed(tmp_path):
    # Two actions earn the same, 10 per episode. Nobody but the judge prefers one of them.
    wanted, found = map(float, WAYS)
    s = dataclasses.replace(
        S, K=2, epsilon=0.3, delta=0.5, rho_min=0.5, rho_max=1.0, e_max=3.0, I_e=40, I_s=20, I_final=20,
        n0=2.0, alpha=0.5, c_stop=0.5, y_stop=0.7, simulation_budget=12 * 60 * QUICK.steps_per_iteration)
    trainer = make_trainer(QUICK)
    task = (lambda env: lambda data: data, features.snapshots(2))
    evaluate = rounds.evaluator(task, TwoWays(), QUICK, np.ones(2))
    spec = [{"entry": 0, "low": found, "high": wanted, "weight": 1.0}]

    def show(state, k, measured):
        return clip(judge.utility({"z": measured.z[k], "spread": measured.spread[k]}, spec))
    run = rounds.Run(trainer, evaluate, show, judge.SimulatedJudge(0.95, 0), s, 0, tmp_path)
    result, log = run.run(), log_of(tmp_path)
    assert [z[0] for z in log[0]["z"]] == pytest.approx([found] * 2, abs=0.25)  # both labels went where learning goes
    # Return could not have told the two ways apart.
    switches = [(e["by"], e["z"][e["favorite"]][0] < -0.1 < e["z"][e["installed"]][0]) for e in log if e["by"]]
    assert ("judge", True) in switches
    assert result["stop"] == "confident" and result["acceptable"]
    final = float(trainer.policy(run.state, result["favorite"])(jnp.zeros((1, 1)), jax.random.PRNGKey(0))[0, 0])
    assert final == pytest.approx(result["z"][0]) == pytest.approx(wanted, abs=0.27)
    assert 10 * pays(final) > 10 - s.epsilon


# The settings

CONFIGS = pathlib.Path(__file__).parents[1] / "configs"
TASKS = [("walker", 1), ("quadruped", 3), ("push_t", None), ("xarm_reach", None), ("point_mass", None)]


def configured(**changes):
    return rounds.read(CONFIGS / "rounds.yaml")._replace(**changes)


def with_returns(files, value):
    return files._replace(config={**files.config, "reference_return": {
        "walker": {1: value, 2: value, 3: value}, "quadruped": {1: value, 2: value, 3: value},
        "push_t": value, "xarm_reach": value, "point_mass": value}})


@pytest.mark.parametrize("task, rung", TASKS)
def test_one_rule_gives_the_settings_of_every_task(task, rung):
    files = with_returns(configured(), 200.0)
    s = rounds.settings(files, task, rung)
    learner = fpopp.config_from_dict(files.plan["tasks"][task]["learners"]["fpopp"])
    assert s.epsilon == pytest.approx(6.0) and s.delta == s.rho_min == files.census["delta"][task]
    assert s.rho_max / s.delta == files.config["rho_max"] and s.e_max / s.epsilon == files.config["e_max"]
    plain = learner.num_timesteps / learner.steps_per_iteration
    for name in ("I_e", "I_s", "I_final"):
        assert getattr(s, name) == max(1, round(files.config[name] * plain))
    assert s.simulation_budget == files.config["simulation_budget"] * learner.num_timesteps
    # Neither of the two budgets ends a run after a few rounds.
    assert s.Q // (s.M * (s.K - 1) + 1) > 20
    assert s.simulation_budget / learner.steps_per_iteration / (s.I_e + s.I_s) > 20


def test_every_setting_of_the_proposals_table_is_in_the_config():
    text = (CONFIGS / "rounds.yaml").read_text()
    for name in ("K", "M", "N_eval", "rho_min", "rho_max", "e_max", "I_e", "I_s", "I_final", "n0", "alpha", "w_max",
                 "n_reset", "Q", "c_stop", "y_stop", "eta_max", "L_min"):
        assert f"\n{name}: " in text or f"\n  {name}: " in text
    assert not set(yaml.safe_load(text)["rule"]) - {f.name for f in dataclasses.fields(rounds.Settings)}


def test_a_task_without_a_reference_return_is_refused():
    files = with_returns(configured(), None)
    with pytest.raises(ValueError, match="reference return"):
        rounds.settings(files, "walker", 1)


def test_the_critic_is_informed_where_the_charge_comes_at_the_end():
    told = configured().config["inform_critic"]
    assert told == {task: task in features.SNAPSHOTS for task, _ in TASKS}


def test_a_real_task_is_put_together_from_the_configs_and_can_be_measured(tmp_path, monkeypatch):
    # Nothing is trained here. The policy is as it was born.
    files = with_returns(configured(), 60.0)
    small = {**files.plan["tasks"]["point_mass"]["learners"]["fpopp"], "num_envs": 8, "batch_size": 8,
             "num_minibatches": 1}
    files = files._replace(plan={**files.plan, "tasks": {**files.plan["tasks"], "point_mass": {
        "learners": {"fpopp": small}}}}, census={**files.census, "episodes": 2})
    drawn = []
    monkeypatch.setattr(strips, "draw", lambda model, qpos, mocap, alive, settings: drawn.append(qpos) or "a strip")
    shown = yaml.safe_load((CONFIGS / "judge_check.yaml").read_text())["strips"]["point_mass"]
    run = rounds.prepare(files, "point_mass", None, 0, tmp_path, strip=shown)
    assert run.trainer.config.labels == files.config["rule"]["K"] and run.trainer.bonus.inform_critic
    measured = run.evaluate(run.state, jax.random.PRNGKey(0), 3, range(4))
    assert measured.J.shape == measured.J_error.shape == measured.spread.shape == (4,) and measured.z.shape == (4, 16)
    returns, psi = features.episodes("point_mass", run.trainer.env, run.trainer.policy(run.state, 2),
                                     jax.random.PRNGKey(0), 3, 100)
    assert measured.J[2] == pytest.approx(float(returns.mean()), rel=1e-4)
    assert measured.J_error[2] == pytest.approx(float(returns.std(ddof=1)) / 3**0.5, rel=1e-2, abs=1e-4)
    np.testing.assert_allclose(measured.z[2], features.behavior(psi / files.scales["point_mass"])[0], rtol=1e-3,
                               atol=1e-3)
    seen = run.clip(run.state, 2, measured)
    assert 0 <= seen.utility <= 1 and seen.strip == "a strip" and drawn[0].shape == (100, 2)
    # The report needs all that was measured of the final policy, and not only what the judge likes.
    assert seen.utility == judge.utility(seen.measured, files.config["utility"]["point_mass"])
    # Passing on the side away from the fragile spot, whose y is positive.
    path = run.wanted.reshape(-1, 2) * files.scales["point_mass"].reshape(-1, 2)
    assert path.shape == (8, 2) and path[:, 1].max() == pytest.approx(0.3, abs=0.01) and path[:, 1].min() > -0.01
