"""One network holds several behaviors, told apart by a label that a robot keeps for an episode."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco_playground._src import mjx_env

from tb_fpo import flow, fpopp


class Unpaid(mjx_env.MjxEnv):
    """Always looks the same and pays nothing. What it was told last is kept in `info`."""

    def __init__(self):
        pass

    def reset(self, rng):
        return mjx_env.State(jnp.zeros(1), jnp.zeros(1), jnp.zeros(()), jnp.zeros(()), {}, {"told": jnp.zeros(1)})

    def step(self, state, action):
        return state.replace(info={**state.info, "told": action})

    xml_path = mj_model = mjx_model = None
    action_size = 1


class PayByLabel:
    """A bonus that wants a different action from every label."""

    wanted = jnp.array([0.5, -0.5])

    def start(self, state):
        return ()

    def step(self, memory, state, label, push):
        return memory, -((state.info["told"][:, 0] - self.wanted[label]) ** 2)

    def known(self, memory):
        return None


class PayAtTheEnd(PayByLabel):
    """The same wish, paid once per episode and on its last step."""

    def start(self, state):
        return jnp.zeros(len(state.done))

    def step(self, memory, state, label, push):
        total = memory + state.info["told"][:, 0]
        pay = -10 * (total / CONFIG.episode_length - self.wanted[label]) ** 2
        return total * (1 - state.done), state.done * pay


CONFIG = fpopp.Config(
    flow=flow.FlowSettings(hidden=(32, 32), activation="silu", output_scale=0.25, flow_steps=10),
    critic_hidden=(64, 64), limits=fpopp.Limits(clip=0.05, loss=20.0, log_ratio=10.0),
    num_pairs=8, learning_rate=1e-3, max_grad_norm=1.0, discount=0.95, gae_lambda=0.95,
    reward_scaling=10.0, value_coef=0.25, num_envs=128, unroll_length=10, batch_size=64,
    num_minibatches=8, num_updates=8, num_timesteps=0, num_evals=1, num_eval_envs=64,
    episode_length=10, labels=2, label_dim=4)


def test_a_robot_keeps_its_label_until_its_episode_ends():
    config = dataclasses.replace(CONFIG, batch_size=128, num_minibatches=1, unroll_length=5)  # half an episode
    trainer, shares = fpopp.Trainer(Unpaid(), config), jnp.array([0.5, 0.5])
    first = trainer.start(0, shares)
    middle = trainer.iterate(first, shares)
    np.testing.assert_array_equal(middle.label, first.label)
    after = trainer.iterate(middle, shares)
    assert 0.3 < np.mean(np.asarray(after.label) != np.asarray(first.label)) < 0.7


def test_labels_are_drawn_as_often_as_their_shares_say():
    config = dataclasses.replace(CONFIG, labels=3, num_envs=4096, batch_size=4096, num_minibatches=1)
    trainer = fpopp.Trainer(Unpaid(), config)

    def frequency(state):
        return np.bincount(np.asarray(state.label), minlength=3) / 4096

    state = trainer.start(0, jnp.array([0.7, 0.2, 0.1]))
    np.testing.assert_allclose(frequency(state), [0.7, 0.2, 0.1], atol=0.03)
    state = trainer.iterate(state, jnp.array([0.0, 0.25, 0.75]))  # one whole episode
    np.testing.assert_allclose(frequency(state), [0.0, 0.25, 0.75], atol=0.03)


@pytest.mark.parametrize("bonus", [PayByLabel(), PayAtTheEnd()], ids=["every step", "on the last step"])
def test_each_label_learns_what_it_alone_is_paid_for(bonus):
    # The last step is one that a time limit ends, which teaches a plain policy nothing.
    trainer, shares = fpopp.Trainer(Unpaid(), CONFIG, bonus), jnp.array([0.5, 0.5])
    start = state = trainer.start(0, shares)
    for _ in range(150):
        state = trainer.iterate(state, shares)
    for label, wanted in enumerate(PayByLabel.wanted):
        act = trainer.policy(state, label)
        # FPO++ first overshoots by up to 0.25 and takes 1000 rounds to come back, with and
        # without labels. One answer for both labels would be 0, which is 0.5 off.
        assert float(act(jnp.zeros((1, 1)), jax.random.PRNGKey(0))[0, 0]) == pytest.approx(float(wanted), abs=0.35)
    for table in ("policy_label", "critic_label"):
        assert np.abs(np.asarray(state.params[table] - start.params[table])).max() > 0.01


def test_a_policy_with_labels_must_be_told_which_one_to_use():
    trainer = fpopp.Trainer(Unpaid(), CONFIG)
    with pytest.raises(ValueError, match="label"):
        trainer.policy(trainer.start(0, jnp.array([0.5, 0.5])))


def test_without_labels_the_network_has_no_extra_input():
    trainer = fpopp.Trainer(Unpaid(), dataclasses.replace(CONFIG, labels=0))
    params = trainer.start(0).params
    assert set(params) == {"policy", "critic"}
    assert params["critic"][0]["w"].shape[0] == 1
