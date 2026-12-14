"""SMERL's push in the place of ours (Section 7.4): labels that solve the task are paid for being recognized."""

import typing

import jax
import jax.numpy as jnp
import optax

from src.behavior import features
from src.learners import flow


class Next(features.Recorder):
    """Keeps what the robot sees after each step in `info`, as the training wrappers replace the rest."""

    def __init__(self, env, policy_obs):
        super().__init__(env, lambda state: state.obs if policy_obs is None else state.obs[policy_obs])

    def _record(self, state):
        return state.replace(info={**state.info, "next_obs": self._measure(state)})


class Episode(typing.NamedTuple):
    """What each robot's running episode has come to."""
    age: jax.Array
    earned: jax.Array


def begin(robots):
    return Episode(jnp.zeros(robots, int), jnp.zeros(robots))


def follow(episode, state, length):
    """Takes one step. Returns the episode to go on with, what it has earned, and whether a whole one has just ended."""
    age, earned = episode.age + 1, episode.earned + state.reward
    whole = (state.done > 0) & ~((state.info["truncation"] > 0) & (age < length))
    fresh = state.done > 0
    return Episode(jnp.where(fresh, 0, age), jnp.where(fresh, 0.0, earned)), earned, whole


class Memory(typing.NamedTuple):
    """Every robot's episode, how many of each label's last episodes solved the task, and 1 while the push is on."""
    episode: Episode
    solved: jax.Array
    on: jax.Array


class SMERL:
    """The push of SMERL as a generator for fpopp.Trainer."""

    def __init__(self, config, threshold, alpha, hidden, activation, learning_rate):
        self.config, self.threshold, self.alpha = config, threshold, alpha
        self.hidden, self.activation, self.learning_rate = hidden, activation, learning_rate

    def networks(self, key, state, told):
        """q(z | s). It sees what the policy sees, without the label."""
        seen = state.info["next_obs"].shape[-1]
        return {"discriminator": flow.init_mlp(key, (seen, *self.hidden, self.config.labels))}

    def optimizers(self):
        return {"discriminator": optax.adam(self.learning_rate)}

    def start(self, state):
        return Memory(begin(len(state.done)), jnp.zeros(self.config.labels), jnp.ones(()))

    def step(self, memory, state, label):
        episode, earned, whole = follow(memory.episode, state, self.config.episode_length)
        return memory._replace(episode=episode), {
            "next_obs": state.info["next_obs"], "over": state.done > 0, "whole": whole, "earned": earned}

    def finish(self, memory, data, params, normalizer):
        """Adds the pay to the reward of a batch, (T, B), once it is known which of its episodes solved the task."""
        row, label, K = data["generated"], data["label"], self.config.labels
        passed = (row["earned"] >= self.threshold).astype(float)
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
        recognized = self._log_q(params, normalizer, row["next_obs"], label) + jnp.log(K)
        pay = memory.on * self.alpha * indicator * jnp.where(jnp.isfinite(recognized), recognized, 0.0)
        return memory._replace(solved=solved), {**data, "reward": data["reward"] + pay,
                                                "generated": {"next_obs": row["next_obs"]}}

    def learn(self, params, normalizer, batch, after, advantage):
        """One step of the discriminator for every step of the policy, on the same states. The advantage stays."""
        label, seen = batch["label"], batch["generated"]["next_obs"]
        fine = jnp.isfinite(seen).all(axis=-1)
        log_q = self._log_q(params, normalizer, jnp.where(fine[..., None], seen, 0.0), label)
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
