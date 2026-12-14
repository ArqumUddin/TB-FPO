"""The push that keeps labels apart: where it is zero, how much it can cost, and that it works."""

import dataclasses
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco_playground._src import mjx_env

from tb_fpo import evaluation, features, flow, fpopp, spacing

K, D = 4, 6
RHO, BETA, FLOOR = 1.0, 5.0, 0.5
BEHAVIORS = jnp.asarray(np.random.default_rng(0).normal(size=(K, D)), jnp.float32)
KNOWN = jnp.zeros(K)  # the spread of labels that each have one behavior
EVERYONE = jnp.arange(K)


def explore(z=BEHAVIORS, spread=KNOWN, favorite=1, **options):
    return spacing.explore(z, spread, favorite, rho=RHO, beta=BETA, beta_epsilon=FLOOR, **options)


def at(distance, center, seed=0):
    """A point at the given D from `center`, in a random direction."""
    u = np.random.default_rng(seed).normal(size=D)
    return center + jnp.asarray(distance * np.sqrt(D) * u / np.linalg.norm(u), jnp.float32)


def alone(push, label):
    """The same push with every other challenger too far away to matter."""
    return push._replace(means=jnp.full_like(push.means, jnp.inf).at[label].set(push.means[label]))


def test_the_kernel_falls_from_one_to_zero_over_its_bandwidth():
    np.testing.assert_allclose(spacing.kernel(jnp.array([0.0, 0.5, -0.5, 50.0]), 0.5),
                               [1, np.exp(-0.5), np.exp(-0.5), 0], atol=1e-7)


def test_a_challenger_pays_nothing_on_the_ring_and_more_on_either_side():
    push = alone(explore(), 0)
    pay = [float(spacing.charge(at(r, BEHAVIORS[1]), 0, push)) for r in (0.0, 0.5, 1.0, 1.5, 30.0)]
    assert pay[2] == pytest.approx(0, abs=1e-5)
    assert pay[0] == pytest.approx(1 - np.exp(-2), abs=1e-5)  # on top of the favorite, as h = rho / 2
    assert pay[1] == pytest.approx(1 - np.exp(-0.5), abs=1e-5) == pytest.approx(pay[3], abs=1e-5)
    assert pay[4] == pytest.approx(1)


def test_a_directed_challenger_pays_nothing_at_its_target_and_the_scout_stays_on_the_ring():
    targets = jnp.stack([at(RHO, BEHAVIORS[1], seed=k) for k in range(K)]).at[3].set(jnp.nan)
    push = explore(targets=targets)
    assert float(spacing.charge(targets[0], 0, alone(push, 0))) == pytest.approx(0, abs=1e-5)
    # Elsewhere on the ring it pays, which the undirected challenger does not.
    elsewhere = at(RHO, BEHAVIORS[1], seed=9)
    assert float(spacing.charge(elsewhere, 0, alone(push, 0))) > 0.5
    assert float(spacing.charge(elsewhere, 3, alone(push, 3))) == pytest.approx(0, abs=1e-5)


def test_the_favorite_is_tied_to_its_own_behavior_and_to_nothing_else():
    for push in (explore(), explore(targets=BEHAVIORS + 1)):
        assert float(spacing.charge(BEHAVIORS[1], 1, push)) == 0
        assert float(spacing.charge(at(0.5, BEHAVIORS[1]), 1, push)) == pytest.approx(1 - np.exp(-0.5), abs=1e-5)
    np.testing.assert_allclose(explore().weight, [BETA, FLOOR, BETA, BETA])


def test_settling_ties_everybody_to_where_they_are_at_the_lowest_weight():
    landed = BEHAVIORS + 0.3
    push = spacing.settle(explore(), landed, KNOWN)
    home = landed.at[1].set(BEHAVIORS[1])  # the favorite keeps its measured behavior
    np.testing.assert_allclose(spacing.charge(home, EVERYONE, push), 0, atol=1e-6)
    np.testing.assert_allclose(spacing.charge(home + 100, EVERYONE, push), 1)  # no crowding, also not at a distance
    np.testing.assert_allclose(push.weight, FLOOR)


def test_each_fellow_challenger_costs_one_unit_and_the_favorite_none():
    z = jnp.stack([jnp.zeros(D), jnp.full(D, 50.0), jnp.zeros(D), jnp.zeros(D)])
    push = explore(z)._replace(center=jnp.zeros((K, D)), radius=jnp.zeros(K))
    assert float(spacing.charge(jnp.zeros(D), 0, push)) == pytest.approx(2)  # labels 2 and 3, not itself
    everyone = push._replace(means=jnp.zeros((K, D)))
    assert float(spacing.charge(jnp.zeros(D), 0, everyone)) == pytest.approx(2)  # nor the favorite


@pytest.mark.parametrize("phase", ["ring", "directed", "settle"])
def test_every_charge_lies_between_0_and_the_number_of_challengers(phase):
    rng = np.random.default_rng(1)
    for trial in range(50):
        z = jnp.asarray(rng.normal(size=(K, D)) * rng.choice([0.0, 0.1, 1.0, 1e20]), jnp.float32)
        spread = jnp.where(jnp.asarray(rng.random(K) < 0.2), jnp.inf, 0.0)
        favorite = int(rng.integers(K))
        push = explore(z, spread, favorite, targets=z[::-1] if phase == "directed" else None)
        push = spacing.settle(push, z + 1, spread) if phase == "settle" else push
        x = jnp.asarray(rng.normal(size=(64, D)) * rng.choice([0.0, 0.5, 3.0, 1e30]), jnp.float32)
        pay = np.asarray(spacing.charge(x, jnp.asarray(rng.integers(K, size=64)), push))
        assert pay.min() >= 0 and pay.max() <= K - 1 + 1e-5


def test_a_label_without_a_behavior_attracts_and_repels_nobody():
    # What features.behavior gives a policy whose episodes all ended too early.
    z, spread = BEHAVIORS.at[2].set(0.0), KNOWN.at[2].set(jnp.inf)
    push = explore(z, spread)
    here = jnp.zeros((1, D))
    gone = alone(push, 3)
    gone = gone._replace(means=gone.means.at[0].set(push.means[0]))
    np.testing.assert_allclose(spacing.charge(here, jnp.array([3]), push), spacing.charge(here, jnp.array([3]), gone))
    # It still has a place to go to, as the favorite's behavior is known.
    assert float(spacing.charge(BEHAVIORS[1], 2, push)) > 0.5
    # While settling it has no home, so nothing holds it.
    np.testing.assert_array_equal(spacing.charge(BEHAVIORS, 2, spacing.settle(push, z, spread)), 0)


def test_a_favorite_without_a_behavior_has_no_ring_around_it():
    push = explore(spread=KNOWN.at[1].set(jnp.inf))
    far = jnp.full(D, 100.0)
    np.testing.assert_array_equal(spacing.charge(jnp.stack([far] * K), EVERYONE, push), 0)
    assert float(spacing.charge(BEHAVIORS[2], 0, push)) >= 1  # the challengers still avoid each other


def test_the_cheapest_place_never_earns_more_than_the_allowance_below_the_best():
    # Proposition 1 for whichever policy is best under the push, with its weight at the floor.
    rng, tolerance = np.random.default_rng(2), 0.3
    places = jnp.asarray(rng.normal(size=(2000, D)), jnp.float32)
    lost = []
    for trial in range(40):
        returns = rng.normal(size=2000) * rng.choice([0.01, 0.1, 1.0])
        z, favorite = jnp.asarray(rng.normal(size=(K, D)), jnp.float32), int(rng.integers(K))
        floor = tolerance / (K - 1)
        push = spacing.explore(z, KNOWN, favorite, rho=RHO, beta=floor, beta_epsilon=floor)
        for label in range(K):
            pushed = returns - np.asarray(push.weight[label] * spacing.charge(places, label, push))
            lost.append(returns.max() - returns[pushed.argmax()])
    assert 0 < max(lost) <= tolerance


# What an episode is charged

SCALE = jnp.full(11, 2.0)  # two feet, one speed


def gait(steps, robots, seed, size=2.0):
    rng = np.random.default_rng(seed)
    draw = lambda *shape: jnp.asarray(size * rng.normal(size=(steps, robots, *shape)), jnp.float32)
    return {"height": draw(), "tilt": draw(), "speed": draw(1), "foot_height": draw(2),
            "foot_down": (draw(2) > 0).astype(float)}


def state(g, done, t):
    info = {"g": jax.tree.map(lambda x: x[t], g)}
    return mjx_env.State(None, None, None, jnp.asarray(done[t], jnp.float32), {}, info)


def pay(bonus, g, done, label, push):
    """The bonus of every step and robot, and the memory at the end."""
    memory, step, rows = bonus.start(state(g, done, 0)), jax.jit(bonus.step), []
    for t in range(len(done)):
        memory, extra = step(memory, state(g, done, t), jnp.asarray(label[t]), push)
        rows.append(np.asarray(extra))
    return np.stack(rows), memory


def episodes(done, length, rng):
    """Cuts 0/1 rows into episodes that end at random or at the time limit, with one label each."""
    label, age = np.zeros(done.shape, int), np.zeros(done.shape[1], int)
    current = rng.integers(K, size=done.shape[1])
    for t in range(len(done)):
        age, label[t] = age + 1, current
        done[t] = (age == length) | (rng.random(done.shape[1]) < 0.01)
        current = np.where(done[t], rng.integers(K, size=done.shape[1]), current)
        age = np.where(done[t], 0, age)
    return label


@pytest.mark.parametrize("kind", ["gait", "snapshots"])
@pytest.mark.parametrize("phase", ["explore", "settle"])
def test_the_whole_bonus_of_any_episode_is_between_0_and_the_allowance(kind, phase):
    steps, robots, length, rng = 300, 32, 40, np.random.default_rng(3)
    done = np.zeros((steps, robots))
    label = episodes(done, length, rng)
    if kind == "gait":
        g, summary, d = gait(steps, robots, 3), features.Window(size=6, length=length, settle=5), 11
    else:
        g, summary, d = jnp.asarray(rng.normal(size=(steps, robots, 2)), jnp.float32), features.Snapshots(4, length), 8
    z = jnp.asarray(rng.normal(size=(K, d)), jnp.float32)
    push = spacing.explore(z, KNOWN, 1, rho=RHO, beta=BETA, beta_epsilon=FLOOR)
    push = spacing.settle(push, z + 1, KNOWN) if phase == "settle" else push
    extra, _ = pay(spacing.Bonus(summary, jnp.ones(d), K, inform_critic=False), g, done, label, push)
    totals, weights = [], []
    for robot in range(robots):
        last = [-1, *np.flatnonzero(done[:, robot])]
        totals += [extra[a + 1 : b + 1, robot].sum() for a, b in zip(last, last[1:])]
        weights += [float(push.weight[label[b, robot]]) for b in last[1:]]
    totals, weights = np.array(totals), np.array(weights)
    assert (totals < 0).sum() > 20
    assert (totals <= 0).all() and (totals >= -weights * (K - 1) - 1e-4).all()


@pytest.mark.parametrize("summary", [features.Window(size=6, length=40, settle=5), features.Snapshots(4, 40)])
def test_a_whole_episode_far_from_home_is_charged_exactly_once(summary):
    g = gait(40, 1, 4)
    g, d = (g, 11) if isinstance(summary, features.Window) else (g["foot_height"], 8)
    far = jnp.full((K, d), 1e3)
    push = spacing.settle(spacing.explore(far, KNOWN, 1, RHO, BETA, FLOOR), far, KNOWN)
    done = np.zeros((40, 1))
    done[-1] = 1
    bonus = spacing.Bonus(summary, jnp.ones(d), K, inform_critic=False)
    extra, _ = pay(bonus, g, done, np.zeros((40, 1), int), push)
    assert extra.sum() == pytest.approx(-FLOOR, rel=1e-5)


def test_features_are_put_on_their_scale_before_any_distance():
    g, summary = jnp.array([[[3.0, 8.0]]]), features.Snapshots(1, 1)
    home = jnp.array([[3.0, 4.0]] * K)
    push = spacing.settle(spacing.explore(home, KNOWN, 1, RHO, BETA, FLOOR), home, KNOWN)
    bonus = spacing.Bonus(summary, jnp.array([1.0, 2.0]), K, inform_critic=False)
    extra, _ = pay(bonus, g, np.ones((1, 1)), np.zeros((1, 1), int), push)
    assert extra[0, 0] == 0


def test_a_feature_that_is_not_a_number_never_reaches_the_reward_or_the_means():
    g = gait(40, 2, 5)
    g["height"] = g["height"].at[20, 0].set(jnp.nan).at[30, 0].set(jnp.inf)
    push = spacing.explore(jnp.zeros((K, 11)), KNOWN, 1, RHO, BETA, FLOOR)
    bonus = spacing.Bonus(features.Window(6, 40), SCALE, K, inform_critic=False)
    extra, memory = pay(bonus, g, np.zeros((40, 2)), np.zeros((40, 2), int), push)
    assert np.isfinite(extra).all()
    assert (extra[20:26, 0] == 0).all() and (extra[20:26, 1] < 0).all()
    assert float(memory.count[0]) == 2 * 35 - 12
    assert np.isfinite(np.asarray(memory.total)).all()


def test_the_shipped_scales_fit_the_features():
    scales = json.loads((pathlib.Path(__file__).parents[1] / "configs/feature_scales.json").read_text())
    g = {**gait(1, 2, 6), "side": jnp.ones((1, 2, 1))}
    bonus = spacing.Bonus(features.Window(1, 40), scales["walker"], K, inform_critic=False)
    # Dividing the feature by scales of another length would fail here.
    _, memory = pay(bonus, g, np.zeros((1, 2)), np.zeros((1, 2), int), explore(jnp.zeros((K, 12))))
    assert memory.total.shape == (K, 12)


def test_the_critic_is_told_what_the_final_charge_will_depend_on():
    g, summary = jnp.array([[[3.0, 8.0]], [[jnp.nan, 6.0]], [[1.0, 1.0]]]), features.Snapshots(3, 3)
    bonus = spacing.Bonus(summary, jnp.array([1.0, 2.0] * 3), K, inform_critic=True)
    push = explore(jnp.zeros((K, 6)))
    _, memory = pay(bonus, g[:2], np.zeros((2, 1)), np.zeros((2, 1), int), push)
    np.testing.assert_allclose(bonus.known(memory), [[3, 4, 0, 3, 0, 0, 2 / 3]], rtol=1e-6)
    assert spacing.Bonus(summary, jnp.ones(6), K, inform_critic=False).known(memory) is None


def test_a_gait_has_nothing_to_tell_the_critic():
    with pytest.raises(ValueError, match="gait"):
        spacing.Bonus(features.Window(6, 40), SCALE, K, inform_critic=True)


# The running means of what each challenger does


def trained(total, count):
    """A trainer's state after an iteration in which the labels did this."""
    return fpopp.TrainState(*[None] * 6, spacing.Memory(None, total, jnp.array(count, float)))


def test_running_means_move_at_the_given_rate_and_only_where_something_was_seen():
    push = explore(jnp.ones((K, D)), KNOWN.at[3].set(jnp.inf))
    total = jnp.stack([jnp.full(D, 10 * 3.0), jnp.zeros(D), jnp.zeros(D), jnp.full(D, 2 * 7.0)])
    state, push = spacing.refresh(trained(total, [10, 0, 0, 2]), push, rate=0.25)
    # Label 3 had no behavior before, so there is nothing to average the first one with.
    np.testing.assert_allclose(push.means, [[1.5] * D, [1.0] * D, [1.0] * D, [7.0] * D])
    assert float(jnp.abs(state.memory.total).sum() + state.memory.count.sum()) == 0
    again = spacing.refresh(state, push, rate=0.25)[1]
    np.testing.assert_array_equal(again.means, push.means)
    blank = push._replace(means=jnp.full((K, D), jnp.inf))
    np.testing.assert_allclose(spacing.refresh(trained(total, [10, 0, 0, 2]), blank, rate=1.0)[1].means[0], 3.0)


def test_the_tally_of_a_round_is_the_mean_of_its_ready_features():
    g = gait(40, 3, 7)
    label = np.tile([0, 0, 2], (40, 1))
    push = spacing.explore(jnp.zeros((K, 11)), KNOWN, 1, RHO, BETA, FLOOR)
    bonus = spacing.Bonus(features.Window(40, 40), SCALE, K, inform_critic=False)
    _, memory = pay(bonus, g, np.zeros((40, 3)), label, push)
    whole = [features.motion({k: v[:, i] for k, v in g.items()}, jnp.ones(40)) / SCALE for i in range(3)]
    np.testing.assert_allclose(memory.count, [2, 0, 1, 0])
    np.testing.assert_allclose(memory.total[0], whole[0] + whole[1], rtol=1e-4)
    np.testing.assert_allclose(memory.total[2], whole[2], rtol=1e-4)


# Whether it works on a learner

WAYS = jnp.array([0.4, -0.6])
TOLERANCE = 0.3  # epsilon, 3% of the best return
LEARNER = fpopp.Config(
    flow=flow.FlowSettings(hidden=(32, 32), activation="silu", output_scale=0.25, flow_steps=10),
    critic_hidden=(64, 64), limits=fpopp.Limits(clip=0.05, loss=20.0, log_ratio=10.0),
    num_pairs=8, learning_rate=1e-3, max_grad_norm=1.0, discount=0.95, gae_lambda=0.95,
    reward_scaling=10.0, value_coef=0.25, num_envs=128, unroll_length=10, batch_size=64,
    num_minibatches=8, num_updates=8, num_timesteps=0, num_evals=1, num_eval_envs=64,
    episode_length=10, labels=2, label_dim=4)


class TwoWays(mjx_env.MjxEnv):
    """Two actions pay the same, 1 per step. What lies between them pays less."""

    def __init__(self):
        pass

    def reset(self, rng):
        return mjx_env.State(jnp.zeros(1), jnp.zeros(1), jnp.zeros(()), jnp.zeros(()), {}, {})

    def step(self, state, action):
        return state.replace(data=action, reward=pays(action[0]))

    xml_path = mj_model = mjx_model = None
    action_size = 1


def pays(action):
    return 1 - 0.4 * jnp.min(jnp.abs(action - WAYS)) ** 2


def as_gait(data):
    """A walker whose height is the action. Everything else about it stays the same."""
    return {"height": data[0], "tilt": jnp.zeros(()), "speed": jnp.zeros(1),
            "foot_height": jnp.zeros(2), "foot_down": jnp.zeros(2)}


# What is recorded, the streamed feature, its scale, and the behavior of always doing `a`. D is the gap in `a`.
KINDS = {"gait": (as_gait, features.Window(4, 10), jnp.full(11, 11**-0.5),
                  lambda a: 11**0.5 * jnp.array([a, *[0] * 9, 1])),
         "snapshots": (lambda data: data, features.Snapshots(2, 10), jnp.ones(2), lambda a: jnp.array([a, a]))}


def make_trainer(kind, config=LEARNER, bonus=spacing.Bonus):
    record, summary, scale, _ = KINDS[kind]
    return fpopp.Trainer(features.Recorder(TwoWays(), record), config, bonus(summary, scale, 2, inform_critic=False))


def explore_from(place, beta, beta_epsilon, rho=1.0):
    """The favorite, label 0, is known to do the first thing. Nothing is known about label 1."""
    return spacing.explore(jnp.stack([place(0.4), 0 * place(0.0)]), [0, np.inf], 0, rho, beta, beta_epsilon)


def train(trainer, state, push, rounds):
    for _ in range(rounds):
        state, push = spacing.refresh(trainer.iterate(state, push=push), push, rate=0.2)
    return state, push


def actions(trainer, state):
    return [float(trainer.policy(state, k)(jnp.zeros((1, 1)), jax.random.PRNGKey(0))[0, 0]) for k in range(2)]


@pytest.fixture(scope="module")
def unpushed():
    trainer = make_trainer("gait")
    state, _ = train(trainer, trainer.start(0), explore_from(KINDS["gait"][3], beta=0.0, beta_epsilon=0.0), 200)
    return actions(trainer, state)


def test_without_the_push_both_labels_end_up_doing_the_same(unpushed):
    assert abs(unpushed[0] - unpushed[1]) < 0.05


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_push_sends_a_challenger_to_the_other_way_and_settling_keeps_it_there(kind):
    trainer, place = make_trainer(kind), KINDS[kind][3]
    state, push = train(trainer, trainer.start(0), explore_from(place, beta=5.0, beta_epsilon=TOLERANCE), 200)
    favorite, challenger = actions(trainer, state)
    assert favorite == pytest.approx(WAYS[0], abs=0.25) and challenger == pytest.approx(WAYS[1], abs=0.25)
    push = spacing.settle(push, jnp.stack([place(favorite), place(challenger)]), [0, 0])
    state, _ = train(trainer, state, push, 50)
    favorite, challenger = actions(trainer, state)
    assert favorite == pytest.approx(WAYS[0], abs=0.25) and challenger == pytest.approx(WAYS[1], abs=0.25)
    assert 10 * min(pays(favorite), pays(challenger)) > 10 - TOLERANCE


@pytest.mark.parametrize("kind", list(KINDS))
def test_at_its_lowest_weight_the_push_costs_no_label_more_than_the_tolerance(kind, unpushed):
    trainer = make_trainer(kind)
    push = explore_from(KINDS[kind][3], beta=TOLERANCE, beta_epsilon=TOLERANCE)  # epsilon / (K - 1), and K is 2
    state, _ = train(trainer, trainer.start(0), push, 200)
    for pushed, plain in zip(actions(trainer, state), unpushed):
        assert 10 * pays(pushed) > 10 * pays(plain) - TOLERANCE


class Fork(TwoWays):
    """Only the first 10 steps matter: they decide how far x gets. Later the state no longer shows it.

    The three scenes are like this. Which way the point mass went round the pillar cannot be
    seen at the goal, and the charge for it comes at step 100.
    """

    def reset(self, rng):
        return super().reset(rng).replace(data=jnp.zeros(2), obs=jnp.zeros(2))

    def step(self, state, action):
        count, x = state.data
        data = jnp.array([jnp.minimum(count + 1, 20), jnp.where(count < 10, x + 0.1 * action[0], 0.5 * x)])
        return state.replace(data=data, obs=data / jnp.array([10, 1]))


def test_a_charge_at_the_end_of_a_long_episode_steers_a_choice_at_its_start():
    config = dataclasses.replace(LEARNER, episode_length=100, unroll_length=30, discount=0.97, num_pairs=4,
                                 num_updates=4)
    place = lambda x: 10**0.5 * jnp.array([x, *[0.0] * 9])  # D is the gap in x at the first snapshot
    bonus = spacing.Bonus(features.Snapshots(10, 100), jnp.full(10, 10**-0.5), 2, inform_critic=True)
    trainer = fpopp.Trainer(features.Recorder(Fork(), lambda data: data[1:]), config, bonus)
    push = spacing.explore(jnp.stack([place(0.5), place(0.0)]), [0, np.inf], 0, rho=1.0, beta=5.0, beta_epsilon=5.0)
    state, _ = train(trainer, trainer.start(0), push, 150)
    reached = []
    for label in range(2):
        _, _, x = evaluation.rollout(Fork(), trainer.policy(state, label), jax.random.PRNGKey(0), 1, 10,
                                     record=lambda data: data[1])
        reached.append(float(x[-1, 0]))
    # With a critic that is not told, both were still within 0.1 of the start after 200 rounds.
    assert reached[0] > 0.25 and reached[1] < -0.25


def test_a_new_round_does_not_compile_again():
    traced = []

    class Counted(spacing.Bonus):
        def step(self, *args):
            traced.append(1)
            return super().step(*args)

    config = dataclasses.replace(LEARNER, num_envs=8, batch_size=8, num_minibatches=1, num_updates=1)
    trainer, place = make_trainer("snapshots", config, Counted), KINDS["snapshots"][3]
    state, push = train(trainer, trainer.start(0), explore_from(place, 5.0, 0.3), 2)
    first = len(traced)
    state, push = train(trainer, state, spacing.settle(push, push.means, np.array([0.0, np.inf])), 2)
    z = np.ones((2, 2))  # as they come from a measurement, in double precision
    push = spacing.explore(z, np.zeros(2), np.int64(1), np.float64(0.7), 3, 0.1, targets=z)
    state, push = train(trainer, state, push, 2)
    trainer.iterate(state, [0.9, 0.1], push)
    assert first > 0 and len(traced) == first
