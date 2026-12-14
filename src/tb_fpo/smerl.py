"""SMERL's push in the place of ours, for a control (Section 7.4): labels are paid for being recognized, and only if
they solve the task. From S. Kumar et al., arXiv:2010.14484, Eq. 5 and Algorithm 1:

  r + alpha * 1[R(tau) >= R* - epsilon] * (log q(z | s_next) - log p(z))

z is the label. R(tau) is what the episode of the step earned in total, and R* the return of a plain learner. Here
it is the reference return of rounds.yaml, and epsilon is the method's own. The learner stays FPO++.
"""

import typing

import jax
import jax.numpy as jnp
import optax
from mujoco_playground import wrapper

from tb_fpo import flow


class Next(wrapper.Wrapper):
    """Keeps what the robot sees after each step in `info`.

    On the last step of an episode the training wrappers replace it by what the next one starts with, but leave `info`
    alone. So this goes inside them, like features.Recorder.
    """

    def __init__(self, env, policy_obs):
        super().__init__(env)
        self._policy_obs = policy_obs

    def reset(self, rng):
        return self._record(self.env.reset(rng))

    def step(self, state, action):
        return self._record(self.env.step(state, action))

    def _record(self, state):
        obs = state.obs if self._policy_obs is None else state.obs[self._policy_obs]
        return state.replace(info={**state.info, "next_obs": obs})


class Episode(typing.NamedTuple):
    """What each robot's running episode has come to."""
    age: jax.Array
    earned: jax.Array  # without any discount and without any push


def begin(robots):
    return Episode(jnp.zeros(robots, int), jnp.zeros(robots))


def follow(episode, state, length):
    """Takes one step. Returns the episode to go on with, what it has earned, and whether a whole one has just ended."""
    # Counted here, as a staggered robot starts with the wrappers' clock moved. Its first episode is cut short by
    # that and says nothing about a label. One that falls has ended by itself, and that says a lot.
    age, earned = episode.age + 1, episode.earned + state.reward
    whole = (state.done > 0) & ~((state.info["truncation"] > 0) & (age < length))
    fresh = state.done > 0
    return Episode(jnp.where(fresh, 0, age), jnp.where(fresh, 0.0, earned)), earned, whole


class Memory(typing.NamedTuple):
    episode: Episode
    solved: jax.Array  # (K,), how many of the episodes of each label that ended last have solved the task
    on: jax.Array  # 1, and 0 in the closing stage


class SMERL:
    """A generator for fpopp.Trainer. Goes with Next.

    SMERL knows how an episode ended before it learns from it, as its SAC learns from stored episodes. FPO++ learns
    from pieces of episodes. Where the end of the episode is in the same batch, the indicator is the true one of that
    episode, also for its earlier steps. A step of an episode that is still running gets what the indicator was on
    average in those episodes of the same label that ended last. That is its best guess, and as fresh as it can be.
    The last episode of the same robot would be no better, since the robot had another label then. The return that a
    round measured would be up to half a round old, and alpha is so large that a label can leave the task far behind
    while nobody looks.
    """

    def __init__(self, config, threshold, alpha, hidden, activation, learning_rate):
        self.config, self.threshold, self.alpha = config, threshold, alpha  # threshold is R* - epsilon
        self.hidden, self.activation, self.learning_rate = hidden, activation, learning_rate

    def networks(self, key, state, told):
        """q(z | s). It sees what the policy sees, without the label."""
        seen = state.info["next_obs"].shape[-1]
        return {"discriminator": flow.init_mlp(key, (seen, *self.hidden, self.config.labels))}

    def optimizers(self):
        return {"discriminator": optax.adam(self.learning_rate)}

    def start(self, state):
        # Nobody has solved the task until an episode has shown it.
        return Memory(begin(len(state.done)), jnp.zeros(self.config.labels), jnp.ones(()))

    def step(self, memory, state, label):
        episode, earned, whole = follow(memory.episode, state, self.config.episode_length)
        return memory._replace(episode=episode), {
            "next_obs": state.info["next_obs"], "over": state.done > 0, "whole": whole, "earned": earned}

    def finish(self, memory, data, params, normalizer):
        """Adds the pay to the reward of a batch, (T, B), once it is known which of its episodes solved the task."""
        row, label, K = data["generated"], data["label"], self.config.labels
        passed = (row["earned"] >= self.threshold).astype(float)  # 0 for a return that is not a number
        # Physics that breaks says nothing about what the label does.
        counted = jax.nn.one_hot(label, K) * (row["whole"] & jnp.isfinite(row["earned"]))[..., None]
        n = counted.sum(axis=(0, 1))
        solved = jnp.where(n > 0, (counted * passed[..., None]).sum(axis=(0, 1)) / jnp.maximum(n, 1), memory.solved)

        def back(later, row):
            over, passed = row
            now = jnp.where(over, passed, later)
            return now, now
        unknown = jnp.full(label.shape[1], jnp.nan)
        _, indicator = jax.lax.scan(back, unknown, (row["over"], jnp.where(row["whole"], passed, jnp.nan)),
                                    reverse=True)
        indicator = jnp.where(jnp.isnan(indicator), solved[label], indicator)
        # p(z) is uniform, also where the shares are not: it is what a label is compared with.
        recognized = self._log_q(params, normalizer, row["next_obs"], label) + jnp.log(K)
        pay = memory.on * self.alpha * indicator * jnp.where(jnp.isfinite(recognized), recognized, 0.0)
        return memory._replace(solved=solved), {**data, "reward": data["reward"] + pay,
                                                "generated": {"next_obs": row["next_obs"]}}

    def learn(self, params, normalizer, batch, after, advantage):
        """One step of the discriminator for every step of the policy, on the same states. The advantage stays."""
        label, seen = batch["label"], batch["generated"]["next_obs"]
        fine = jnp.isfinite(seen).all(axis=-1)
        log_q = self._log_q(params, normalizer, jnp.where(fine[..., None], seen, 0.0), label)
        # SMERL draws its labels evenly. With the shares of the method a label would be recognized by how often it is
        # drawn, and the favorite would be paid for that alone. So every label counts the same.
        own = jax.nn.one_hot(label, self.config.labels) * fine[..., None]
        n = own.sum(axis=(0, 1))
        means = (own * log_q[..., None]).sum(axis=(0, 1)) / jnp.maximum(n, 1)
        return advantage, -means.sum() / jnp.maximum((n > 0).sum(), 1)

    def _log_q(self, params, normalizer, seen, label):
        mean, std = normalizer.mean, normalizer.std
        if self.config.policy_obs is not None:
            mean, std = mean[self.config.policy_obs], std[self.config.policy_obs]
        logits = flow.mlp(params["discriminator"], self.activation, (seen - mean) / std)
        return jnp.take_along_axis(jax.nn.log_softmax(logits), label[..., None], axis=-1)[..., 0]

    def forget(self, state, labels):
        """What was known of these labels no longer holds, as they have been recycled."""
        solved = state.generated.solved
        for k in labels:
            solved = solved.at[k].set(0.0)
        return state._replace(generated=state.generated._replace(solved=solved))

    def log(self, state):
        """For the log of a round. Where nobody solves the task nobody is paid, and the run had no push at all."""
        return {"solved": state.generated.solved}

    def stop(self, state):
        """Nothing is paid from here on."""
        return state._replace(generated=state.generated._replace(on=jnp.zeros(())))
