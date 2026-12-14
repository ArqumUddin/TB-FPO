"""The control "substitute generators" of Section 7.4: the push of SMERL (arXiv:2010.14484) and that of RePPO
(arXiv:2610.36425) in the place of ours, under the method's unchanged selection rule. The formulas are checked against
numbers worked out by hand. Nothing but toys and made-up measurements is run here."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from mujoco_playground._src import mjx_env

from tb_fpo import features, fpopp, judge, reppo, rounds, smerl, spacing, trials
from test_controls import PHASE, S, calm, changes, job, planned, ready, settings, situations  # noqa: F401
from test_generators import TINY, network, on_cpu, size, small
from test_rounds import SHORT, SMALL, Fixed, at, clip, log_of, make_run, same
from test_spacing import KINDS, LEARNER, TOLERANCE, TwoWays, WAYS, actions, explore_from, gait, make_trainer, pays
from test_spacing import train
from test_trials import budget as room

SWITCHES = {"SMERL": {"recognition": "smerl"}, "RePPO": {"repulsion": "reppo", "networks": "separate"}}
NUMBERS = {name: PHASE.files.config[name] for name in ("smerl", "reppo")}
SEPARATE = dataclasses.replace(LEARNER, separate=True)


# The method stays what it is


@on_cpu
@pytest.mark.parametrize("kind, expected", [
    ("gait", [532.5864410, 1161.1271802, 5.9360752, 6.1173935, 9.9179020]),
    ("snapshots", [532.5122965, 1161.0445477, 5.9363360, 6.1155357, 0.5110325813])])
def test_separate_networks_learn_the_numbers_from_before_there_were_substitutes(kind, expected):
    # Written down with the code as it was then. test_generators.py has those of the method itself.
    trainer = make_trainer(kind, dataclasses.replace(TINY, separate=True))
    state, push = train(trainer, trainer.start(0), explore_from(KINDS[kind][3], 5.0, TOLERANCE), 3)
    parts = [size(state.params[part]) for part in ("policy", "critic", "policy_label", "critic_label")]
    assert [*parts, size(push.means)] == pytest.approx(expected, rel=1e-6)
    assert state.generated is None and len(state.params) == 4


def test_the_two_are_arms_that_change_one_switch_each_and_repulsion_has_separate_networks():
    assert {arm: changes(arm) for arm in SWITCHES} == {arm: (rule, {}) for arm, rule in SWITCHES.items()}
    assert set(SWITCHES) < set(PHASE.config["groups"]["generators"]["arms"])
    assert {name: rounds.CHOICES[name][0] for name in ("recognition", "repulsion")} == {
        "recognition": "none", "repulsion": "ring"}


@pytest.mark.parametrize("wrong, why", [
    ({"recognition": "smerl", "repulsion": "reppo", "networks": "separate"}, "one push"),
    ({"recognition": "smerl", "delivery": "linear"}, "one push"), ({"recognition": "smerl", "push": False}, "one push"),
    ({"recognition": "smerl", "noise": "scheduled"}, "one push"), ({"repulsion": "reppo"}, "separate")])
def test_switches_that_would_say_nothing_together_are_refused(wrong, why):
    with pytest.raises(ValueError, match=why):
        dataclasses.replace(S, **wrong)


@pytest.mark.parametrize("arm", SWITCHES)
def test_only_the_push_is_planned_differently_and_everything_is_decided_alike(arm, situations):  # noqa: F811
    s, different = settings(arm), set()
    for seeds, before, measured in situations:
        mine, methods = planned(before, s, seeds), planned(before, S, seeds)
        different |= {part for part in methods if not np.array_equal(mine[part], methods[part], equal_nan=True)}
        assert mine["beta"] == mine["beta_epsilon"] == 0  # nothing is left of our own
        decided = [rounds.decide(before, *measured, lambda k: clip(k / 4), judge.SimulatedJudge(0.85, 3), each)
                   for each in (s, S)]
        assert str(decided[0]) == str(decided[1])
    assert different == {"beta", "beta_epsilon"}


# SMERL by hand


def constant(*probabilities):
    """A discriminator without hidden layers that gives these, whatever it sees."""
    return {"discriminator": [{"w": jnp.zeros((1, len(probabilities))), "b": jnp.log(jnp.array(probabilities))}]}


PLAIN = fpopp.running_statistics.init_state(fpopp.specs.Array((1,), jnp.dtype("float32")))  # changes nothing


def recognizer(labels=4, length=3, threshold=9.7, **numbers):
    config = dataclasses.replace(LEARNER, labels=labels, episode_length=length)
    return smerl.SMERL(config, threshold, **{**NUMBERS["smerl"], **numbers})


def row_of(reward, done=0.0, truncation=0.0, seen=0.0):
    """One robot after one step, as the training wrappers give it."""
    return mjx_env.State(None, None, jnp.array([reward]), jnp.array([done]), {},
                         {"truncation": jnp.array([truncation]), "next_obs": jnp.array([[seen]])})


def collected(generator, rows, label):
    """What one robot's batch looks like when it is over, and the memory."""
    memory, kept = generator.start(row_of(0.0)), []
    for row, k in zip(rows, label):
        memory, one = generator.step(memory, row, jnp.array([k]))
        kept.append(one)
    stack = lambda *x: jnp.stack(x)
    data = {"reward": jnp.stack([row.reward for row in rows]), "label": jnp.array(label)[:, None],
            "generated": jax.tree.map(stack, *kept)}
    return memory, data


def test_a_step_is_paid_alpha_times_log_q_minus_log_p_if_its_episode_solves_the_task():
    # Three steps of label 0 that earn 3 + 3 + 4 = 10 >= 9.7, then three of label 1 that earn 9.
    rows = [row_of(3.0), row_of(3.0), row_of(4.0, done=1.0, truncation=1.0),
            row_of(3.0), row_of(3.0), row_of(3.0, done=1.0, truncation=1.0)]
    generator = recognizer()
    memory, data = collected(generator, rows, [0, 0, 0, 1, 1, 1])
    memory, data = generator.finish(memory, data, constant(0.7, 0.1, 0.1, 0.1), PLAIN)
    # log 0.7 - log 0.25 = 1.0296194, times alpha = 10.
    np.testing.assert_allclose(data["reward"][:, 0], [13.296194, 13.296194, 14.296194, 3, 3, 3], rtol=1e-6)
    np.testing.assert_array_equal(memory.solved, [1, 0, 0, 0])


def test_every_step_of_an_episode_that_ended_gets_the_indicator_of_that_episode():
    # The label solved the task in one of two episodes. That half is for episodes that are still running, and not for
    # the first steps of these two.
    rows = [row_of(5.0), row_of(5.0, done=1.0), row_of(4.0), row_of(4.0, done=1.0)]
    generator = recognizer()
    memory, data = collected(generator, rows, [0, 0, 0, 0])
    _, data = generator.finish(memory, data, constant(0.7, 0.1, 0.1, 0.1), PLAIN)
    np.testing.assert_allclose(data["reward"][:, 0], [15.296194, 15.296194, 4, 4], rtol=1e-6)


def test_a_label_that_is_taken_for_another_one_pays_for_it():
    generator = recognizer()
    memory, data = collected(generator, [row_of(10.0, done=1.0)], [1])
    _, data = generator.finish(memory, data, constant(0.7, 0.1, 0.1, 0.1), PLAIN)
    assert float(data["reward"][0, 0]) == pytest.approx(10 + 10 * math.log(0.1 / 0.25))  # 10 - 9.1629


@pytest.mark.parametrize("earned, solved", [(9.7, 1.0), (9.69, 0.0), (math.nan, 0.0)])
def test_the_task_is_solved_from_the_reference_return_minus_epsilon_on(earned, solved):
    generator = recognizer()
    memory, data = collected(generator, [row_of(earned, done=1.0)], [2])
    memory, _ = generator.finish(memory, data, constant(0.25, 0.25, 0.25, 0.25), PLAIN)
    assert float(memory.solved[2]) == solved


def test_a_running_episode_is_paid_for_as_often_as_its_label_has_solved_the_task_lately():
    solved = [row_of(10.0, done=1.0), row_of(1.0, done=1.0), row_of(1.0), row_of(1.0)]
    generator = recognizer()
    memory, data = collected(generator, solved, [0, 0, 0, 1])
    memory, data = generator.finish(memory, data, constant(0.4, 0.4, 0.1, 0.1), PLAIN)
    paid = 10 * math.log(0.4 / 0.25)
    # One of two episodes of label 0 did, so half. Nothing is known of label 1, which counts as not solved.
    np.testing.assert_allclose(data["reward"][:, 0], [10 + paid, 1, 1 + paid / 2, 1], rtol=1e-6)
    # In the next batch no episode of label 0 ends, and what was known stays.
    memory, data = generator.step(memory, row_of(1.0), jnp.array([0]))
    data = {"reward": jnp.ones((1, 1)), "label": jnp.array([[0]]), "generated": jax.tree.map(lambda x: x[None], data)}
    memory, data = generator.finish(memory, data, constant(0.4, 0.4, 0.1, 0.1), PLAIN)
    assert float(data["reward"][0, 0]) == pytest.approx(1 + paid / 2) and float(memory.solved[0]) == 0.5


def test_an_episode_that_a_staggered_start_cut_short_says_nothing_about_its_label():
    # It ends by the time limit after one step out of three. One that falls after one step did fail.
    generator = recognizer()
    for truncation, known in ((1.0, 0.5), (0.0, 0.0)):
        memory, data = collected(generator, [row_of(1.0, done=1.0, truncation=truncation)], [0])
        memory, data = generator.finish(memory._replace(solved=jnp.full(4, 0.5)), data,
                                        constant(0.7, 0.1, 0.1, 0.1), PLAIN)
        assert float(memory.solved[0]) == known
        assert float(data["reward"][0, 0]) == pytest.approx(1 + known * 10.296194)


def test_the_discriminator_is_told_the_states_and_counts_every_label_the_same():
    generator = recognizer(labels=2)
    batch = {"label": jnp.array([[0, 0, 0, 1]]), "generated": {"next_obs": jnp.zeros((1, 4, 1))}}
    advantage = jnp.arange(4.0)[None]
    learn = lambda params: generator.learn(params, PLAIN, batch, None, advantage)
    kept, loss = learn(constant(0.6, 0.4))
    # The mean over the labels of -log q, and not that over the rows. The favorite has more robots than the others,
    # and p(z) is uniform in SMERL.
    assert float(loss) == pytest.approx(-(math.log(0.6) + math.log(0.4)) / 2)
    np.testing.assert_array_equal(kept, advantage)  # the policy is paid in reward and in no other way
    step = jax.grad(lambda params: learn(params)[1])
    np.testing.assert_allclose(step(constant(0.5, 0.5))["discriminator"][0]["b"], 0, atol=1e-7)
    assert float(step(constant(0.75, 0.25))["discriminator"][0]["b"][0]) == pytest.approx(0.25)


def test_the_last_state_of_an_episode_is_the_one_before_the_reset():
    config = dataclasses.replace(TINY, episode_length=2)
    env = fpopp.training_env(smerl.Next(features.Recorder(Shown(), lambda data: data), None), config)
    state, seen = env.reset(jax.random.split(jax.random.PRNGKey(0), 1)), []
    for a in (0.3, 0.6, 0.9):
        state = env.step(state, jnp.array([[a]]))
        seen.append((float(state.obs[0, 0]), float(state.info["next_obs"][0, 0])))
    np.testing.assert_allclose(seen, [[0.3, 0.3], [0.0, 0.6], [0.9, 0.9]], rtol=1e-6)


def test_broken_physics_reaches_neither_the_pay_nor_the_share_nor_the_discriminator():
    rows = [row_of(10.0, done=1.0), row_of(5.0, seen=math.nan), row_of(math.nan, done=1.0, seen=math.inf),
            row_of(10.0, done=1.0, seen=math.nan)]
    generator = recognizer(labels=2)
    params = jax.tree.map(lambda x: x + 0.1, constant(0.6, 0.4))  # with weights, so that the state matters
    memory, data = collected(generator, rows, [0, 0, 0, 1])
    before = data["reward"]
    memory, data = generator.finish(memory, data, params, PLAIN)
    # The broken episode of label 0 has no return. Its steps are not paid for, and it does not count as a failure.
    added = np.asarray(data["reward"] - before)[:, 0]
    assert added[0] == pytest.approx(10 * math.log(0.6 / 0.5), rel=1e-5) and (added[1], added[3]) == (0, 0)
    np.testing.assert_array_equal(memory.solved, [1, 1])
    batch = jax.tree.map(lambda x: x.swapaxes(0, 1), data)
    loss, step = jax.value_and_grad(lambda p: generator.learn(p, PLAIN, batch, None, jnp.zeros((1, 4)))[1])(params)
    assert float(loss) == pytest.approx(-math.log(0.6), rel=1e-5)  # of the one state that is whole
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(step))


# RePPO by hand

L2 = NUMBERS["reppo"]["length_squared"]


def repulsion(d, F, known=None, **numbers):
    known = [True] * len(d) if known is None else known
    given = {name: NUMBERS["reppo"][name] for name in ("offset", "length_squared", "neighbors", "cap")}
    return np.asarray(reppo.repulsion(jnp.array(d, jnp.float32), jnp.array(F, jnp.float32), jnp.array(known),
                                      **{**given, **numbers}))


def test_two_members_push_each_other_apart_as_worked_out_by_hand():
    # f+ = (3 - 1 + 1, 1 - 1 + 1) = (3, 1). g(0.1) = log(1.1 / 0.9) = 0.2006707 and g(0) = 0, so the gap squared is
    # 0.0402687 and the kernel exp(-0.402687) = 0.668521. 2 sqrt(3) / 0.1 = 34.641016. Together 4.647212, which is
    # then multiplied by 2 / (1 - 0.01) = 2.020202 for the first and by 2 for the second.
    p = repulsion([[0.1], [0.0]], [3, 1], cap=1e9)
    np.testing.assert_allclose(p[:, 0], [9.388306, -9.294424], rtol=2e-5)
    # With the cap of the paper, only the direction is left of so large a push.
    np.testing.assert_allclose(repulsion([[0.1], [0.0]], [3, 1])[:, 0], [1, -1], rtol=1e-6)


def test_the_cap_keeps_the_direction_and_leaves_a_small_push_alone():
    d, F = [[0.15, -0.05], [0.1, 0.05]], [0, 0]
    free, capped = repulsion(d, F, cap=1e9), repulsion(d, F)
    size_of = np.linalg.norm(free, axis=1)
    assert (size_of > 1).all()
    np.testing.assert_allclose(capped, free / size_of[:, None], rtol=1e-5)
    # Far apart the kernel has died, and the cap does not blow up what is left of it.
    far = repulsion([[0.0], [0.5]], [0, 0])
    expected = 20 * math.exp(-math.log(3) ** 2 / 0.1) * math.log(3)  # 1.2599e-4
    np.testing.assert_allclose(far[:, 0], [-2 * expected, expected * 2 / 0.75], rtol=1e-3)


def test_only_the_nearest_members_count():
    d, F = [[0.0], [0.05], [-0.1]], [0, 0, 0]
    b = [math.log((1 + x[0]) / (1 - x[0])) for x in d]
    from_one = lambda i: 20 * math.exp(-((b[0] - b[i]) ** 2) / 0.1) * (b[0] - b[i]) * 2
    assert repulsion(d, F, neighbors=1, cap=1e9)[0, 0] == pytest.approx(from_one(1), rel=1e-4)
    assert repulsion(d, F, cap=1e9)[0, 0] == pytest.approx(from_one(1) + from_one(2), rel=1e-4)  # 8 or all there are


def test_a_descriptor_at_its_limit_is_clipped_before_the_logarithm():
    # (d + 1) / 2 stops at 1e-6 from either end, where g is -+13.8 and its slope 1 / (2 * 1e-6).
    p = repulsion([[1.0], [1.0 - 2e-6]], [0, 0], cap=1e9)
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p, 0, atol=1)  # both are clipped to the same place


def test_members_that_nobody_has_seen_or_that_do_the_same_are_not_pushed():
    p = repulsion([[0.1], [math.nan], [0.0]], [3, math.nan, 1], [True, False, True])
    np.testing.assert_allclose(p[:, 0], [1, 0, -1], rtol=1e-6)
    np.testing.assert_array_equal(repulsion([[0.1, 0.2]] * 2, [3, 1]), 0)


def test_the_better_of_two_neighbors_pushes_harder():
    # The same distance on either side, so the two would cancel out. Their f+ are 1 and 9, with square roots 1 and 3.
    p = repulsion([[0.0], [0.1], [-0.1]], [0, 0, 8], cap=1e9)
    one = 20 * math.exp(-0.402687) * 0.2006707 * 2
    assert p[0, 0] == pytest.approx((3 - 1) * one, rel=1e-4)


def member(stream, length=3, **numbers):
    config = dataclasses.replace(SEPARATE, labels=2, episode_length=length, critic_hidden=())
    return reppo.RePPO(config, stream, **{**NUMBERS["reppo"], **numbers})


def ways(x, reward=1.0, done=0.0, truncation=0.0):
    """Two robots on a start-to-finish task, at these places."""
    ones = jnp.ones(2)
    return mjx_env.State(None, None, reward * ones, done * ones, {},
                         {"truncation": truncation * ones, "g": jnp.array(x, jnp.float32)[:, None]})


def episode(generator, memory, places, label=(0, 1), reward=1.0):
    """One whole episode of both robots. Gives the memory and what was kept of every step."""
    kept = []
    for t, x in enumerate(places):
        last = float(t == len(places) - 1)
        memory, row = generator.step(memory, ways(x, reward, last, last), jnp.array(label))
        kept.append(row)
    data = {"label": jnp.tile(jnp.array(label), (len(places), 1)),
            "generated": jax.tree.map(lambda *x: jnp.stack(x), *kept)}
    return generator.finish(memory, data, None, None)


def test_the_descriptor_is_the_debiased_moving_average_of_whole_episodes():
    generator = member(features.Snapshots(1, 1), length=1)
    memory = generator.start(ways([0, 0]))
    memory, _ = episode(generator, memory, [[0.5, -0.5]])
    # At first the signals are only squashed. One episode is the whole average, so nothing pulls it to 0.
    d, F, known = generator.members(memory)
    np.testing.assert_allclose(d[:, 0], [math.tanh(0.5), -math.tanh(0.5)], rtol=1e-6)
    np.testing.assert_allclose(F, 1)
    assert known.all()
    # From then on they are measured from the mean 0 in units of the deviation 0.5 of all robots so far.
    memory, _ = episode(generator, memory, [[1.0, -0.5]], reward=3.0)
    d, F, _ = generator.members(memory)
    np.testing.assert_allclose(d[0, 0], (0.99 * math.tanh(0.5) + math.tanh(2.0)) / 1.99, rtol=1e-6)
    np.testing.assert_allclose(F, (0.99 * 1 + 3) / 1.99, rtol=1e-6)


def test_the_mean_and_the_deviation_of_a_signal_are_those_of_all_that_was_seen():
    generator, rng = member(features.Snapshots(1, 1), length=1), np.random.default_rng(0)
    memory, places = generator.start(ways([0, 0])), rng.normal(1.2, 0.05, (20, 2))
    for x in places:
        memory, _ = episode(generator, memory, [x])
    assert float(memory.mean[0]) == pytest.approx(places.mean(), rel=1e-5)
    assert float(memory.deviation[0]) == pytest.approx(places.std(), rel=1e-3)


def test_every_entry_of_a_snapshot_task_is_seen_at_its_own_instant():
    generator = member(features.Snapshots(2, 4), length=4)  # after steps 2 and 4
    memory, data = episode(generator, generator.start(ways([0, 0])), [[9, 9], [1, 2], [9, 9], [3, 4]])
    expected = np.zeros((4, 2, 2))
    expected[1, :, 0], expected[3, :, 1] = np.tanh([1, 2]), np.tanh([3, 4])
    np.testing.assert_allclose(data["generated"]["signal"], expected, rtol=1e-6)
    d, *_ = generator.members(memory)
    np.testing.assert_allclose(d, np.tanh([[1, 3], [2, 4]]), rtol=1e-6)


@pytest.mark.parametrize("more", [{}, {"heading": (), "side": (1,)}], ids=["walker", "with a heading and a side"])
def test_the_signals_of_a_gait_are_the_plain_averages_in_its_feature(more):
    g, rng = gait(50, 1, 8), np.random.default_rng(9)
    g |= {name: jnp.asarray(rng.normal(size=(50, 1, *shape)), jnp.float32) for name, shape in more.items()}
    psi = features.motion({k: v[:, 0] for k, v in g.items()}, jnp.ones(50))
    mean = jax.vmap(reppo.averages)(g).mean(axis=(0, 1))
    # The deviations of the height of the torso and of the two feet are what is lost.
    feet = 4 + ("heading" in more)
    lost = [1, feet + 2, feet + 3]
    np.testing.assert_allclose(mean, np.delete(np.asarray(psi), lost), rtol=1e-4)


def test_a_gait_is_described_from_after_the_settle_steps_like_its_feature():
    generator = member(features.Window(1, 4, settle=2), length=4)
    g = gait(4, 2, 3)
    state = lambda t: mjx_env.State(None, None, jnp.ones(2), jnp.full(2, float(t == 3)), {}, {
        "truncation": jnp.full(2, float(t == 3)), "g": jax.tree.map(lambda x: x[t], g)})
    memory, rows = generator.start(state(0)), []
    for t in range(4):
        memory, row = generator.step(memory, state(t), jnp.array([0, 1]))
        rows.append(row["signal"])
    expected = np.tanh(np.asarray(jax.vmap(reppo.averages)(g)))
    assert not np.any(rows[:2])
    np.testing.assert_allclose(jnp.stack(rows[2:]), expected[2:], rtol=1e-6)
    data = {"label": jnp.tile(jnp.array([0, 1]), (4, 1)), "generated": {"signal": jnp.stack(rows)}}
    memory, _ = generator.finish(memory, data, None, None)
    np.testing.assert_allclose(generator.members(memory)[0], expected[2:].mean(axis=0), rtol=1e-5)


def test_broken_physics_and_episodes_that_were_cut_short_reach_no_average():
    generator = member(features.Snapshots(2, 4), length=4)
    memory, _ = episode(generator, generator.start(ways([0, 0])), [[1, 1], [1, 2], [1, 1], [3, 4]])
    before = generator.members(memory)
    for places in ([[1, 1], [math.nan, math.inf], [1, 1], [3, 4]], [[1, 1], [1, 2]]):
        after, data = episode(generator, memory, places)
        assert np.isfinite(data["generated"]["signal"]).all() and np.isfinite(data["generated"]["p"]).all()
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(after))
        assert same(generator.members(after), before)
    broken, _ = episode(generator, memory, [[1, 1], [1, 2], [1, 1], [3, 4]], reward=math.nan)
    assert same(generator.members(broken), before)
    # The next episode starts from nothing again.
    fine, _ = episode(generator, broken, [[1, 1], [1, 2], [1, 1], [3, 4]])
    assert all(np.isfinite(x).all() for x in generator.members(fine))


def test_the_push_is_mixed_into_the_advantage_as_worked_out_by_hand():
    # Two chunks of two steps and a critic that always says 0. The signal is 1 on the first step of the one and on the
    # second of the other, with a discount of 0.5. Its advantages are 1, 0 and 0.5, 1, with the mean 0.625 and the
    # deviation 0.4145781.
    generator = member(features.Window(1, 3))
    generator.config = dataclasses.replace(generator.config, discount=0.5)
    critic = {"behavior_critic": [{"w": jnp.zeros((2, 1, 1)), "b": jnp.zeros((2, 1))}]}
    batch = {"obs": jnp.zeros((2, 2, 1)), "label": jnp.array([[0, 0], [1, 1]]), "known": None,
             "truncation": jnp.zeros((2, 2)), "termination": jnp.zeros((2, 2)),
             "generated": {"signal": jnp.array([[1.0, 0.0], [0.0, 1.0]])[..., None],
                           "p": jnp.array([[0.5, 0.5], [-1.0, -1.0]])[..., None]}}
    after = jnp.zeros((2, 1)), jnp.array([0, 1]), None
    task = jnp.array([[1.0, -1.0], [2.0, 0.0]])
    mixed, loss = generator.learn(critic, PLAIN, batch, after, task)
    along = np.array([[0.9045340, -1.5075567], [-0.3015113, 0.9045340]])
    np.testing.assert_allclose(mixed, np.array([[1, -1], [2, 0]]) + [[0.5], [-1.0]] * along, rtol=1e-5)
    # What the critic should have said: 1, 0 and 0.5 * 0.95 * 1, 1.
    assert float(loss) == pytest.approx((1 + 0 + 0.475**2 + 1) / 4, rel=1e-5)


@pytest.mark.parametrize("stream, adds", [(features.Window(1, 3), 0.0), (features.Snapshots(1, 3), 1.0)])
def test_a_time_limit_ends_a_snapshot_task_and_hides_what_follows_a_gait(stream, adds):
    # The last snapshot is taken on the last step. With the rule for a gait nobody would ever learn from it.
    generator = member(stream)
    critic = {"behavior_critic": [{"w": jnp.zeros((2, 1, 1)), "b": jnp.full((2, 1), 0.5)}]}
    batch = {"obs": jnp.zeros((1, 2, 1)), "label": jnp.array([[0, 0]]), "known": None,
             "truncation": jnp.array([[0.0, 1.0]]), "termination": jnp.zeros((1, 2)),
             "generated": {"signal": jnp.array([[[0.5 * 0.05], [1.0]]]), "p": jnp.ones((1, 2, 1))}}
    _, loss = generator.learn(critic, PLAIN, batch, (jnp.zeros((1, 1)), jnp.array([0]), None), jnp.zeros((1, 2)))
    # The critic says 0.5 everywhere. The first signal is just what keeps that true with a discount of 0.95.
    errors = {0.0: [0.0, 0.0], 1.0: [0.95 * 0.95 * 0.5, 0.5]}[adds]
    assert float(loss) == pytest.approx(np.mean(np.square(errors)), abs=1e-6)


# In the trainer


class Shown(TwoWays):
    """The state shows what was done. From a state that never changes nobody could recognize a label."""

    def step(self, state, action):
        return state.replace(data=action, obs=action, reward=pays(action[0]))


def make(arm, config=LEARNER, kind="gait", **numbers):
    """The toy of two equally paid actions under one of the two pushes. Its best return is 10."""
    record, summary, scale, _ = KINDS[kind]
    env = features.Recorder(Shown(), record)
    if arm == "SMERL":
        env = smerl.Next(env, config.policy_obs)
        generator = smerl.SMERL(config, 10 - TOLERANCE, **{**NUMBERS["smerl"], **numbers})
    else:
        config = dataclasses.replace(config, separate=True)
        generator = reppo.RePPO(config, summary, **{**NUMBERS["reppo"], **numbers})
    return fpopp.Trainer(env, config, spacing.Bonus(summary, scale, config.labels, kind == "snapshots"), generator)


OFF = explore_from(KINDS["gait"][3], 0.0, 0.0)  # as the rounds have it for both


@pytest.mark.parametrize("arm, name, rate", [("SMERL", "discriminator", 3e-4),
                                             ("RePPO", "behavior_critic", LEARNER.learning_rate)])
def test_their_networks_are_trained_with_the_policy_and_saved_with_it(arm, name, rate):
    trainer = make(arm, TINY)
    before = trainer.start(0)
    after, _ = train(trainer, before, OFF, 2)
    assert set(after.params) == {"policy", "critic", "policy_label", "critic_label", name}
    assert not same(before.params[name], after.params[name])
    # Two iterations of two passes over two minibatches. Adam's first steps are about as long as its rate.
    moved = max(float(jnp.abs(a - b).max()) for a, b in zip(*map(jax.tree.leaves, (
        before.params[name], after.params[name]))))
    assert rate < moved <= 8.01 * rate


def test_the_discriminator_has_the_size_and_the_rate_of_the_config():
    made = make("SMERL", TINY).start(0).params["discriminator"]
    assert [layer["w"].shape for layer in made] == [(1, 256), (256, 256), (256, 2)]
    assert NUMBERS["smerl"] == {"alpha": 10.0, "hidden": [256, 256], "activation": "relu", "learning_rate": 3e-4}
    assert NUMBERS["reppo"] == {"decay": 0.99, "offset": 1.0, "length_squared": 0.1, "neighbors": 8, "cap": 1.0}


def test_every_policy_has_a_behavior_critic_with_one_output_per_signal():
    made = make("RePPO", TINY).start(0).params["behavior_critic"]
    assert [layer["w"].shape for layer in made] == [(2, 1, 64), (2, 64, 64), (2, 64, 8)]  # 11 entries, 3 deviations
    told = make("RePPO", TINY, "snapshots").start(0).params["behavior_critic"]
    assert told[0]["w"].shape == (2, 1 + 2 + 1, 64)  # what the method tells its critic there, it tells this one too


@pytest.mark.parametrize("arm", SWITCHES)
def test_once_stopped_the_policy_is_trained_for_the_task_alone(arm):
    # All else being equal, the same as without any push.
    trainer = make(arm, TINY)
    plain = fpopp.Trainer(trainer.env, trainer.config, trainer.bonus)
    state = trainer.start(0)
    if arm == "SMERL":  # as if every label had solved the task, or there would be nothing to stop
        state = state._replace(generated=state.generated._replace(solved=jnp.ones(2)))
    else:
        generated = state.generated
        state = state._replace(generated=generated._replace(
            average=generated.average.at[0].set(0.1), weight=jnp.ones(2)))
    ours = {name: plain.start(0).params[name] for name in plain.start(0).params}
    assert same(ours, {name: state.params[name] for name in ours})
    alone = plain.iterate(plain.start(0), None, OFF)
    pushed, stopped = (trainer.iterate(each, None, OFF) for each in (state, trainer.generator.stop(state)))
    policies = [each.params["policy"] for each in (alone, stopped, pushed)]
    for a, b in zip(jax.tree.leaves(policies[0]), jax.tree.leaves(policies[1]), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    assert not same(policies[0], policies[2])


def test_repulsion_without_separate_networks_is_refused():
    with pytest.raises(ValueError, match="separate"):
        reppo.RePPO(LEARNER, features.Window(4, 10), **NUMBERS["reppo"])


# In a whole run


def runner(arm):
    """A trainer of three labels as the arm has it, and settings for a few short rounds."""
    config = dataclasses.replace(SMALL, separate=arm == "RePPO")
    summary = features.Snapshots(2, 10)
    env = features.Recorder(Shown(), lambda data: data)
    generator = None
    if arm == "SMERL":  # a return that the untrained toy has now and then
        env, generator = smerl.Next(env, None), smerl.SMERL(config, 9.0, **NUMBERS["smerl"])
    elif arm == "RePPO":
        generator = reppo.RePPO(config, summary, **NUMBERS["reppo"])
    bonus = spacing.Bonus(summary, jnp.ones(2), config.labels, inform_critic=True)
    s = settings(arm, dataclasses.replace(SHORT, y_stop=0.0, simulation_budget=room(4)))
    return fpopp.Trainer(env, config, bonus, generator), s


@pytest.mark.parametrize("arm", SWITCHES)
def test_a_run_that_was_stopped_goes_on_as_if_nothing_had_happened(arm, tmp_path):
    trainer, s = runner(arm)
    whole = make_run(trainer, tmp_path / "whole", s)
    result = whole.run()
    partly = make_run(trainer, tmp_path / "partly", s)
    partly.round(), partly.round()
    again = make_run(trainer, tmp_path / "partly", s)  # all it knows is in the folder
    kept = again.state
    # The checkpoint has what the push has learned so far.
    name = {"SMERL": "discriminator", "RePPO": "behavior_critic"}[arm]
    assert same(kept.params[name], partly.state.params[name]) and same(kept.generated, partly.state.generated)
    learned = kept.generated.solved if arm == "SMERL" else kept.generated.average
    assert np.asarray(learned).any()
    assert again.run() == result and result["rounds"] == 4
    assert log_of(tmp_path / "partly") == log_of(tmp_path / "whole") and same(again.state, whole.state)


@pytest.mark.parametrize("arm", SWITCHES)
def test_a_run_differs_from_the_method_in_the_push_alone(arm, tmp_path, monkeypatch):
    logs, results, seen = {}, {}, {}
    for name in ("TB-FPO", arm):
        trainer, s = runner(name)
        calls, iterate = [], trainer.iterate
        monkeypatch.setattr(trainer, "iterate", lambda *args: calls.append(args) or iterate(*args))
        made = make_run(trainer, tmp_path / name, s, asked=Fixed(votes=1), evaluate=calm)
        results[name], logs[name], seen[name] = made.run(), log_of(tmp_path / name), calls
    assert results[arm] == results["TB-FPO"]
    for e, mine in zip(logs["TB-FPO"], logs[arm], strict=True):
        assert mine["beta"] == mine["beta_epsilon"] == 0 < e["beta"]
        assert {k for k in e if e[k] != mine[k]} == {"beta", "beta_epsilon"}
        assert "generator" not in e and mine["generator"].keys() == {
            "SMERL": {"solved"}, "RePPO": {"known", "d", "F", "p"}}[arm]
    assert any(np.any(mine["generator"][{"SMERL": "solved", "RePPO": "p"}[arm]]) for mine in logs[arm])
    for (_, shares, push), (state, mine, other) in zip(seen["TB-FPO"], seen[arm], strict=True):
        assert np.array_equal(shares, mine) and not np.asarray(other.weight).any()
    # The published push is on in both phases of every round, and off in the closing stage.
    on = [float(state.generated.on) for state, *_ in seen[arm]]
    assert on == [1.0] * (len(on) - s.I_final) + [0.0] * s.I_final


def test_a_recycled_label_starts_with_the_favorites_behavior_critic_and_without_a_descriptor():
    trainer, _ = runner("RePPO")
    state = trainer.start(0)
    generated = state.generated
    state = state._replace(generated=generated._replace(average=generated.average + 1, weight=generated.weight + 1))
    after = trainer.generator.forget(rounds.recycle(state, [2], 1, 0.01, jax.random.PRNGKey(0), True), [2])
    assert same(network(after.params, 2, "behavior_critic"), network(state.params, 1, "behavior_critic"))
    assert same(network(after.params, 0, "behavior_critic"), network(state.params, 0, "behavior_critic"))
    assert trainer.generator.members(after.generated)[2].tolist() == [True, True, False]
    assert not np.asarray(after.generated.average[2]).any()


def test_a_run_forgets_what_a_label_did_before_it_was_recycled(tmp_path):
    trainer, s = runner("RePPO")
    run, recycled = make_run(trainer, tmp_path, s), []
    while not recycled:
        recycled = run.round()["recycled"]
    known = trainer.generator.members(run.state.generated)[2].tolist()
    assert known == [k not in recycled for k in range(3)]
    assert log_of(tmp_path)[-1]["generator"]["known"] == [True] * 3  # the log has it as it was


def test_a_recycled_label_has_not_solved_the_task_yet():
    trainer, _ = runner("SMERL")
    state = trainer.start(0)
    state = state._replace(generated=state.generated._replace(solved=jnp.ones(3)))
    assert trainer.generator.forget(state, [0, 2]).generated.solved.tolist() == [0, 1, 0]


@pytest.mark.parametrize("arm, task, rung", [
    *((arm, *cell) for arm in SWITCHES for cell in (("walker", 1), ("quadruped", 3), ("point_mass", None)))])
def test_a_real_task_is_put_together_as_the_arm_says(arm, task, rung, tmp_path):
    # Its training step is only checked for whether everything fits together. Nothing is trained.
    phase = small(ready(PHASE))
    made = trials.prepare(phase, job(arm, task=task, rung=rung), tmp_path)
    generator, about = made.trainer.generator, trials.described(phase, job(arm, task=task, rung=rung))
    assert made.trainer.config.separate == (arm == "RePPO")
    top, epsilon = phase.files.config["reference_return"][task], about["settings"]["epsilon"]
    top = top[rung] if rung else top
    if arm == "SMERL":
        assert generator.threshold == top - epsilon and about["generator"] == {"R_star": top, **NUMBERS["smerl"]}
    else:
        lost = {"walker": 3, "quadruped": 5, "point_mass": 0}[task]
        assert generator.start(made.state.env_state).total.shape[1] == len(phase.files.scales[task]) - lost
        assert about["generator"] == NUMBERS["reppo"]
    assert yaml.safe_load(yaml.safe_dump(about)) == about
    assert "generator" not in trials.described(phase, job(task=task, rung=rung))
    push = spacing.explore(made.standing.z, made.standing.spread, 0, 1.0, 0.0, 0.0)
    after = jax.eval_shape(lambda state: made.trainer.iterate(state, None, push), made.state)
    assert jax.tree.map(jnp.shape, after) == jax.tree.map(jnp.shape, made.state)


# Whether they learn


def final(trainer, iterations, seed):
    """What the two labels do after training, without noise."""
    state, _ = train(trainer, trainer.start(seed), OFF, iterations)
    return actions(trainer, state)


def two_ways(found):
    """Whether each label has taken another one of the two ways, and both are paid in full."""
    return (sorted(found) == pytest.approx(sorted(map(float, WAYS)), abs=0.27)
            and 10 * min(map(pays, found)) > 10 - TOLERANCE)


@pytest.mark.parametrize("arm", SWITCHES)
def test_both_pushes_find_the_two_ways(arm):
    # After 200 iterations both had done so on all of 8 seeds. Without any push none of 8 did, and neither did separate
    # networks.
    assert two_ways(final(make(arm), 100, seed=0))


def test_without_a_push_separate_networks_go_the_same_way():
    # Or the test above would say nothing about the repulsion.
    plain = fpopp.Trainer(features.Recorder(Shown(), KINDS["gait"][0]), SEPARATE,
                          spacing.Bonus(*KINDS["gait"][1:3], 2, inform_critic=False))
    found = final(plain, 100, seed=0)
    assert abs(found[0] - found[1]) < 0.1 and not two_ways(found)
