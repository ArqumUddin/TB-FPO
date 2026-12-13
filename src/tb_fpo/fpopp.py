"""FPO++: the objective (Section 3.4 of the proposal) and the training loop.

policy_loss is ported to JAX from the authors' released code:
  https://github.com/amazon-far/fpo-control, commit 8f460e4,
  isaaclab_experiments/isaaclab_fpo/isaaclab_fpo/algorithms/fpo.py
That file carries this notice:
  Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION. All rights reserved.
  SPDX-License-Identifier: BSD-3-Clause
The license text is in licenses/BSD-3-Clause.txt.

The training loop follows the FPO authors' trainer for Playground, so that a score
can be compared with theirs and any difference comes from the objective:
  https://github.com/akanazawa/fpo, commit 418c255, playground/ (Apache-2.0)
"""

import dataclasses
import time
import typing

import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo.losses import compute_gae
from mujoco_playground import wrapper

from tb_fpo import evaluation, flow, fpo


@dataclasses.dataclass(frozen=True)
class Limits:
    clip: float
    # The proposal leaves these two out. The authors need them: without a limit,
    # one badly fitted action gives a ratio that swamps the whole batch.
    loss: float
    log_ratio: float


def policy_loss(old_loss, new_loss, advantage, limits):
    """The negated objective. Losses are (..., N), one column per stored pair."""
    advantage = advantage[..., None]
    log_ratio = jnp.minimum(old_loss, limits.loss) - jnp.minimum(new_loss, limits.loss)
    # The value is limited but the gradient passes through, so a pair at the
    # limit is still pulled back.
    limited = jnp.minimum(log_ratio, limits.log_ratio)
    ratio = jnp.exp(log_ratio + jax.lax.stop_gradient(limited - log_ratio))
    better = jnp.minimum(ratio * advantage,
                         jnp.clip(ratio, 1 - limits.clip, 1 + limits.clip) * advantage)
    worse = ratio * advantage - jnp.abs(advantage) / (2 * limits.clip) * (ratio - 1) ** 2
    # Averaged over the pairs, where the proposal sums. Only the overall scale
    # differs, and the authors' learning rate belongs to the average.
    return -jnp.mean(jnp.where(advantage > 0, better, worse))


def sample_tau(key, shape, settings):
    # The authors stay off the two ends of flow time, where the loss is unstable.
    return jax.random.uniform(key, shape, minval=0.005, maxval=0.995)


OBJECTIVES = {"fpopp": (flow.matching_loss, policy_loss, sample_tau),
              "fpo": (fpo.matching_loss, fpo.policy_loss, fpo.sample_tau)}


@dataclasses.dataclass(frozen=True)
class Config:
    flow: flow.FlowSettings
    critic_hidden: tuple[int, ...]
    limits: Limits
    num_pairs: int  # N_mc, the stored pairs per action
    learning_rate: float
    max_grad_norm: float  # of the policy's gradient
    discount: float
    gae_lambda: float
    reward_scaling: float
    value_coef: float
    num_envs: int
    unroll_length: int  # steps per chunk
    batch_size: int  # chunks per minibatch
    num_minibatches: int
    num_updates: int  # passes over each batch of experience
    num_timesteps: int
    num_evals: int
    num_eval_envs: int
    episode_length: int
    # Set when observations are a dictionary, as on Spot.
    policy_obs: str | None = None
    critic_obs: str | None = None
    objective: str = "fpopp"
    # Start each robot at a random point of its first episode. Otherwise all of them
    # stay in step, and a short round shows the policy one slice of the episode only.
    staggered: bool = False
    # K, the number of behaviors one network holds (Section 5.1). 0 trains a plain policy.
    labels: int = 0
    label_dim: int = 8  # size of the vector that each label owns

    def __post_init__(self):
        if self.batch_size * self.num_minibatches % self.num_envs:
            raise ValueError("batch_size * num_minibatches must be a multiple of num_envs")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {self.objective}")

    @property
    def steps_per_iteration(self):
        return self.batch_size * self.num_minibatches * self.unroll_length


def config_from_dict(settings, overrides=None):
    """Settings as read from YAML, where lists stand in for tuples."""
    settings = {**settings, **(overrides or {})}
    settings["flow"] = flow.FlowSettings(**{**settings["flow"], "hidden": tuple(settings["flow"]["hidden"])})
    settings["limits"] = Limits(**settings["limits"])
    settings["critic_hidden"] = tuple(settings["critic_hidden"])
    return Config(**settings)


class TrainState(typing.NamedTuple):
    params: dict  # "policy" and "critic"
    opt_state: typing.Any
    normalizer: typing.Any
    env_state: typing.Any
    key: jax.Array
    label: typing.Any = None  # per robot, kept for a whole episode
    memory: typing.Any = None  # what the bonus has to remember about the running episodes


class Result(typing.NamedTuple):
    curve: list  # one entry per evaluation
    params: dict
    normalizer: typing.Any


def split_chunks(tree, unroll):
    """(T, B, ...) to (chunks, unroll, ...)."""
    def split(x):
        x = x.reshape(-1, unroll, *x.shape[1:]).swapaxes(1, 2)
        return x.reshape(-1, unroll, *x.shape[3:])
    return jax.tree.map(split, tree)


def following_obs(obs, unroll):
    """The observation after each chunk, from T + 1 rows, in split_chunks order."""
    return jax.tree.map(lambda x: x[unroll::unroll].reshape(-1, *x.shape[2:]), obs)


def _pick(obs, name):
    return obs if name is None else obs[name]


def _labeled(obs, params, table, label):
    """Appends the vector that each row's label owns. Both networks are told the label this way."""
    return obs if label is None else jnp.concatenate([obs, params[table][label]], axis=-1)


def _policy_input(params, normalizer, config, obs, label):
    obs = _pick(running_statistics.normalize(obs, normalizer), config.policy_obs)
    return _labeled(obs, params, "policy_label", label)


def act(params, normalizer, config, obs, noise, label=None):
    """The action before squashing. Zero noise gives the deterministic policy."""
    return flow.integrate(params["policy"], config.flow, _policy_input(params, normalizer, config, obs, label), noise)


def policy(params, normalizer, config, env, noise_scale=0.0, label=None):
    """The trained policy as a function. Zero-sampled unless given a noise scale."""
    if (label is None) == bool(config.labels):
        raise ValueError(f"a policy with {config.labels} labels cannot be run with label {label}")

    def squashed(obs, key):
        batch = jax.tree.leaves(obs)[0].shape[:-1]
        noise = noise_scale * jax.random.normal(key, (*batch, env.action_size))
        rows = None if label is None else jnp.broadcast_to(label, batch)
        return jnp.tanh(act(params, normalizer, config, obs, noise, rows))
    return squashed


def draw_labels(key, shares, num_envs):
    # The logarithm of a zero share is minus infinity, which is never drawn.
    return jax.random.categorical(key, jnp.log(shares), shape=(num_envs,))


def _make_iteration(env, config, optimizer, bonus=None):
    steps_per_env = config.steps_per_iteration // config.num_envs
    matching_loss, policy_loss, sample_tau = OBJECTIVES[config.objective]

    def value(params, obs, label, known):
        obs = _labeled(_pick(obs, config.critic_obs), params, "critic_label", label)
        obs = obs if known is None else jnp.concatenate([obs, known], axis=-1)
        return flow.mlp(params["critic"], config.flow.activation, obs)[..., 0]

    def collect(state, key, shares, push):
        def step(carry, key):
            env_state, label, memory = carry
            key_noise, key_tau, key_eps = jax.random.split(key, 3)
            shape = (config.num_envs, env.action_size)
            action = act(state.params, state.normalizer, config, env_state.obs,
                         jax.random.normal(key_noise, shape), label)
            pairs = (config.num_envs, config.num_pairs)
            tau = sample_tau(key_tau, pairs, config.flow)
            eps = jax.random.normal(key_eps, (*pairs, env.action_size))
            old_loss = matching_loss(state.params["policy"], config.flow,
                                     _policy_input(state.params, state.normalizer, config, env_state.obs, label),
                                     action, tau, eps)
            nxt = env.step(env_state, jnp.tanh(action))
            truncation = nxt.info["truncation"]
            row = {"obs": env_state.obs, "action": action, "tau": tau, "eps": eps,
                   "old_loss": old_loss, "reward": nxt.reward, "truncation": truncation,
                   "termination": nxt.done * (1 - truncation), "label": label, "known": None}
            if bonus is not None:
                row["known"] = bonus.known(memory)
                memory, row["bonus"] = bonus.step(memory, nxt, label, push)
            if label is not None:
                # A key of its own, so that a plain policy sees the random numbers it always did.
                fresh = draw_labels(jax.random.fold_in(key, 1), shares, config.num_envs)
                label = jnp.where(nxt.done > 0, fresh, label)
            return (nxt, label, memory), row
        return jax.lax.scan(step, (state.env_state, state.label, state.memory), jax.random.split(key, steps_per_env))

    def loss(params, normalizer, batch, after):
        new_loss = matching_loss(params["policy"], config.flow,
                                 _policy_input(params, normalizer, config, batch["obs"], batch["label"]),
                                 batch["action"], batch["tau"], batch["eps"])
        values = value(params, running_statistics.normalize(batch["obs"], normalizer), batch["label"], batch["known"])
        obs_after, *told_after = after
        reward, truncation, termination = (batch[k] for k in ("reward", "truncation", "termination"))
        reward = reward * config.reward_scaling
        if bonus is not None:
            # compute_gae drops the reward of a step that a time limit ends, as what would have
            # followed is unknown. The bonus of that step is known, and a start-to-finish task
            # has no other. With the critic's own value for everything else, it is what remains.
            extra = batch["bonus"] * config.reward_scaling
            reward = jnp.where(truncation > 0, values, reward) + extra
            truncation, termination = jnp.zeros_like(truncation), termination + truncation
        # compute_gae wants time first.
        targets, advantage = compute_gae(
            truncation.T, termination.T, reward.T, values.T,
            value(params, running_statistics.normalize(obs_after, normalizer), *told_after),
            config.gae_lambda, config.discount)
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        # The observation after a time limit belongs to the next episode, so the
        # critic has no valid target on that step.
        error = (targets.T - values) * (1 - batch["truncation"])
        return (policy_loss(batch["old_loss"], new_loss, advantage.T, config.limits)
                + config.value_coef * jnp.mean(error**2))

    def iteration(state, shares, push):
        key, key_collect, key_update = jax.random.split(state.key, 3)
        (env_state, label, memory), data = collect(state, key_collect, shares, push)
        # A new label after a chunk belongs to a new episode, and no value is carried back from there.
        last = env_state.obs, label, bonus.known(memory) if bonus else None
        after = following_obs(jax.tree.map(lambda x, last: jnp.concatenate([x, last[None]]),
                                           (data["obs"], data["label"], data["known"]), last), config.unroll_length)
        # The stored losses used the old statistics. The FPO trainer updates
        # first and compares across the two, and that is kept.
        normalizer = running_statistics.update(state.normalizer, data["obs"])
        chunks = split_chunks(data, config.unroll_length)

        def minibatch(carry, index):
            params, opt_state = carry
            batch, following = jax.tree.map(lambda x: x[index], (chunks, after))
            grads = jax.grad(loss)(params, normalizer, batch, following)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), None

        def update(carry, key):
            order = jax.random.permutation(key, config.batch_size * config.num_minibatches)
            return jax.lax.scan(minibatch, carry, order.reshape(config.num_minibatches, -1))

        (params, opt_state), _ = jax.lax.scan(update, (state.params, state.opt_state),
                                              jax.random.split(key_update, config.num_updates))
        return TrainState(params, opt_state, normalizer, env_state, key, label, memory)

    return iteration


def training_env(env, config):
    return wrapper.wrap_for_brax_training(env, episode_length=config.episode_length)


def first_states(env, config, key):
    key_reset, key_clock = jax.random.split(key)
    state = jax.jit(env.reset)(jax.random.split(key_reset, config.num_envs))
    if config.staggered:
        # Only the clock is moved. The first episode is cut short at a random time,
        # and every later one has full length.
        steps = jax.random.randint(key_clock, (config.num_envs,), 0, config.episode_length)
        state.info["steps"] = steps.astype(state.info["steps"].dtype)
    return state


class Trainer:
    """FPO++ in pieces: `start`, then `iterate` as often as wanted, with a look at the policy in between.

    `bonus` is added to the task's reward. It has `start(state)`, which gives its memory for the robots'
    first states, and `step(memory, state, label, push)`, which gives the new memory and one payment per
    robot. `push` is whatever `iterate` was called with, so its numbers can change without compiling again.
    `known(memory)` gives the numbers per robot that the critic is told besides the observation, or None.
    """

    def __init__(self, env, config, bonus=None):
        self.env, self.config, self.bonus = env, config, bonus
        self.wrapped = training_env(env, config)
        # Only the policy's gradient is limited, as one badly fitted action can make
        # it enormous. Sharing one limit would let the critic's larger gradient
        # shrink the policy's step.
        self.optimizer = optax.multi_transform(
            {"policy": optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
                                   optax.adam(config.learning_rate)),
             "critic": optax.adam(config.learning_rate)},
            lambda params: {name: name.removesuffix("_label") for name in params})
        self._iteration = jax.jit(_make_iteration(self.wrapped, config, self.optimizer, bonus))

    def start(self, seed, shares=None):
        config = self.config
        key_policy, key_critic, key_reset, _, key = jax.random.split(jax.random.PRNGKey(seed), 5)
        env_state = first_states(self.wrapped, config, key_reset)
        sizes = jax.tree.map(lambda x: x.shape[-1], env_state.obs)
        extra = config.label_dim if config.labels else 0
        memory = self.bonus.start(env_state) if self.bonus else None
        known = self.bonus.known(memory) if self.bonus else None
        told = extra + (0 if known is None else known.shape[-1])
        params = {
            "policy": flow.init(key_policy, config.flow, _pick(sizes, config.policy_obs) + extra, self.env.action_size),
            "critic": flow.init_mlp(key_critic, (_pick(sizes, config.critic_obs) + told, *config.critic_hidden, 1)),
        }
        label = None
        if config.labels:
            shape = (config.labels, config.label_dim)
            # As large as a normalized observation, so the network can hear it from the start.
            params["policy_label"] = jax.random.normal(jax.random.fold_in(key_policy, 1), shape)
            params["critic_label"] = jax.random.normal(jax.random.fold_in(key_critic, 1), shape)
            label = draw_labels(jax.random.fold_in(key_reset, 1), self._shares(shares), config.num_envs)
        normalizer = running_statistics.init_state(
            jax.tree.map(lambda n: specs.Array((n,), jnp.dtype("float32")), sizes))
        return TrainState(params, self.optimizer.init(params), normalizer, env_state, key, label, memory)

    def iterate(self, state, shares=None, push=None):
        """Collects one batch and learns from it. `shares` is how often each label is drawn."""
        return self._iteration(state, self._shares(shares), push)

    def _shares(self, shares):
        """Labels have equal shares unless told otherwise (Section 5.9)."""
        k = self.config.labels
        # Always of the same type, or the iteration would be compiled once for each.
        return jnp.asarray([1 / k] * k if shares is None else shares, jnp.float32) if k else None

    def policy(self, state, label=None, noise_scale=0.0):
        return policy(state.params, state.normalizer, self.config, self.env, noise_scale, label)


def train(env, config, seed, progress=lambda point: None, eval_env=None):
    """Trains on `env`. The learning curve is scored on `eval_env` if one is given."""
    scored = eval_env or env
    key_eval = jax.random.split(jax.random.PRNGKey(seed), 5)[3]
    start = time.perf_counter()
    trainer = Trainer(env, config)
    state = trainer.start(seed)
    # FPO's published scores come from sampled actions, FPO++'s from zero-sampling.
    returns = jax.jit(lambda params, normalizer, key: [
        evaluation.returns(scored, policy(params, normalizer, config, scored, scale), key,
                           config.num_eval_envs, config.episode_length) for scale in (0.0, 1.0)])
    total = config.num_timesteps // config.steps_per_iteration
    curve, done = [], 0
    for target in np.linspace(0, total, config.num_evals).round().astype(int):
        for _ in range(target - done):
            state = trainer.iterate(state)
        done = int(target)
        episode, sampled = map(np.asarray, returns(state.params, state.normalizer, jax.random.fold_in(key_eval, done)))
        curve.append({"steps": done * config.steps_per_iteration, "seconds": time.perf_counter() - start,
                      "return": float(episode.mean()), "return_std": float(episode.std()),
                      "sampled_return": float(sampled.mean())})
        progress(curve[-1])
    return Result(curve, state.params, state.normalizer)
