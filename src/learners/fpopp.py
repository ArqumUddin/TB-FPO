"""FPO++: the objective (Section 3.4 of the proposal) and the training loop."""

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

from src import rewards
from src.behavior import evaluation
from src.learners import flow, fpo, gaussian


@dataclasses.dataclass(frozen=True)
class Limits:
    clip: float
    loss: float
    log_ratio: float


def policy_loss(old_loss, new_loss, advantage, limits):
    """The negated objective, with a column per stored pair. Ported from fpo-control, see docs/DECISIONS.md."""
    advantage = advantage[..., None]
    log_ratio = jnp.minimum(old_loss, limits.loss) - jnp.minimum(new_loss, limits.loss)
    limited = jnp.minimum(log_ratio, limits.log_ratio)
    ratio = jnp.exp(log_ratio + jax.lax.stop_gradient(limited - log_ratio))
    better = jnp.minimum(ratio * advantage,
                         jnp.clip(ratio, 1 - limits.clip, 1 + limits.clip) * advantage)
    worse = ratio * advantage - jnp.abs(advantage) / (2 * limits.clip) * (ratio - 1) ** 2
    return -jnp.mean(jnp.where(advantage > 0, better, worse))


def sample_tau(key, shape, settings):
    return jax.random.uniform(key, shape, minval=0.005, maxval=0.995)


class Objective(typing.NamedTuple):
    """A policy class and how it is trained."""
    matching_loss: typing.Callable
    policy_loss: typing.Callable
    sample_tau: typing.Callable
    init: typing.Callable = flow.init
    act: typing.Callable = flow.integrate
    entropy: typing.Callable | None = None


OBJECTIVES = {"fpopp": Objective(flow.matching_loss, policy_loss, sample_tau),
              "fpo": Objective(fpo.matching_loss, fpo.policy_loss, fpo.sample_tau),
              "ppo": Objective(gaussian.surprise, fpo.policy_loss, sample_tau, gaussian.init, gaussian.act,
                               gaussian.entropy)}


@dataclasses.dataclass(frozen=True)
class Config:
    """Settings of a learner. A chunk is `unroll_length` steps, and `batch_size` counts the chunks of a minibatch.
    `label_every_layer` gives the policy its label again at every layer of the flow network after the first."""
    flow: flow.FlowSettings
    critic_hidden: tuple[int, ...]
    limits: Limits
    num_pairs: int
    learning_rate: float
    max_grad_norm: float | None
    discount: float
    gae_lambda: float
    reward_scaling: float
    value_coef: float
    num_envs: int
    unroll_length: int
    batch_size: int
    num_minibatches: int
    num_updates: int
    num_timesteps: int
    num_evals: int
    num_eval_envs: int
    episode_length: int
    policy_obs: str | None = None
    critic_obs: str | None = None
    objective: str = "fpopp"
    staggered: bool = False
    labels: int = 0
    label_dim: int = 8
    separate: bool = False
    entropy_cost: float = 0.0
    label_every_layer: bool = False

    def __post_init__(self):
        if self.batch_size * self.num_minibatches % self.num_envs:
            raise ValueError("batch_size * num_minibatches must be a multiple of num_envs")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"unknown objective {self.objective}")
        if self.entropy_cost and not OBJECTIVES[self.objective].entropy:
            raise ValueError(f"the policy of {self.objective} has no entropy that could be paid for")

    @property
    def steps_per_iteration(self):
        return self.batch_size * self.num_minibatches * self.unroll_length

    @property
    def network(self):
        """The settings of the policy's network, which is told the label once or at every layer."""
        if self.label_every_layer and self.labels:
            return dataclasses.replace(self.flow, repeated=self.label_dim)
        return self.flow


def config_from_dict(settings, overrides=None):
    """Settings as read from YAML, where lists stand in for tuples."""
    settings = {**settings, **(overrides or {})}
    network = gaussian.Settings if settings.get("objective") == "ppo" else flow.FlowSettings
    settings["flow"] = network(**{**settings["flow"], "hidden": tuple(settings["flow"]["hidden"])})
    settings["limits"] = Limits(**settings["limits"])
    settings["critic_hidden"] = tuple(settings["critic_hidden"])
    return Config(**settings)


class TrainState(typing.NamedTuple):
    """All that training goes on from. `memory` is the bonus's, and `generated` a generator's."""
    params: dict
    opt_state: typing.Any
    normalizer: typing.Any
    env_state: typing.Any
    key: jax.Array
    label: typing.Any = None
    memory: typing.Any = None
    generated: typing.Any = None


class Result(typing.NamedTuple):
    curve: list
    params: dict
    normalizer: typing.Any


def split_chunks(tree, unroll):
    """(T, B, ...) to (chunks, unroll, ...)."""
    def split(x):
        x = x.reshape(-1, unroll, *x.shape[1:]).swapaxes(1, 2)
        return x.reshape(-1, unroll, *x.shape[3:])
    return jax.tree.map(split, tree)


def following(rows, last, unroll):
    """What comes after each chunk, in split_chunks order. `last` is what comes after all T rows."""
    def follow(x, last):
        return jnp.concatenate([x[unroll::unroll], last[None]]).reshape(-1, *x.shape[2:])
    return jax.tree.map(follow, rows, last)


def _pick(obs, name):
    return obs if name is None else obs[name]


def _labeled(obs, params, table, label):
    """Appends the vector that each row's label owns. Both networks are told the label this way."""
    return obs if label is None else jnp.concatenate([obs, params[table][label]], axis=-1)


def _own(networks, label, config, run):
    """What `run(network)` gives for a batch, each row from the network that its label owns."""
    if not config.separate:
        return run(networks)
    every = jax.vmap(run)(networks)
    own = label.reshape(1, *label.shape, *[1] * (every.ndim - label.ndim - 1))
    return jnp.take_along_axis(every, own, axis=0)[0]


def _ask_policy(question, params, normalizer, config, obs, label, *details):
    """Puts `act`, `matching_loss` or `entropy` of the policy's class to a batch, each row with its own label."""
    obs = _pick(running_statistics.normalize(obs, normalizer), config.policy_obs)
    inputs = _labeled(obs, params, "policy_label", label)
    return _own(params["policy"], label, config, lambda network: question(network, config.network, inputs, *details))


def act(params, normalizer, config, obs, noise, label=None):
    """The action before squashing. Zero noise gives the deterministic policy."""
    return _ask_policy(OBJECTIVES[config.objective].act, params, normalizer, config, obs, label, noise)


def policy(params, normalizer, config, env, noise_scale=0.0, label=None):
    """The trained policy as a function. Zero-sampled unless given a noise scale."""
    if (label is None) == bool(config.labels):
        raise ValueError(f"a policy with {config.labels} labels cannot be run with label {label}")
    if config.separate:
        params = {**params, "policy": jax.tree.map(lambda x: x[label], params["policy"])}
        config = dataclasses.replace(config, separate=False)

    def squashed(obs, key):
        batch = jax.tree.leaves(obs)[0].shape[:-1]
        noise = noise_scale * jax.random.normal(key, (*batch, env.action_size))
        rows = None if label is None else jnp.broadcast_to(label, batch)
        return jnp.tanh(act(params, normalizer, config, obs, noise, rows))
    return squashed


def draw_labels(key, shares, num_envs):
    return jax.random.categorical(key, jnp.log(shares), shape=(num_envs,))


def training_env(env, config):
    return wrapper.wrap_for_brax_training(env, episode_length=config.episode_length)


def first_states(env, config, key):
    key_reset, key_clock = jax.random.split(key)
    state = jax.jit(env.reset)(jax.random.split(key_reset, config.num_envs))
    if config.staggered:
        steps = jax.random.randint(key_clock, (config.num_envs,), 0, config.episode_length)
        state.info["steps"] = steps.astype(state.info["steps"].dtype)
    return state


def _limited(config):
    """Limits the policy's gradient and not the critic's, with a limit of its own for every separate policy."""
    if config.max_grad_norm is None:
        return optax.identity()
    limit = optax.clip_by_global_norm(config.max_grad_norm)
    if not config.separate:
        return limit
    return optax.GradientTransformation(limit.init, lambda grads, state, params=None: (
        jax.vmap(lambda own: limit.update(own, state)[0])(grads), state))


def evaluation_key(seed):
    """The one of a seed's keys that `Trainer.start` leaves to those who measure the policy."""
    return jax.random.split(jax.random.PRNGKey(seed), 5)[3]


class Trainer:
    """FPO++ in pieces: `start`, then `iterate` as often as wanted, with a look at the policy in between."""

    def __init__(self, env, config, bonus=None, generator=None):
        if config.separate and not config.labels:
            raise ValueError("separate networks belong to labels, and there are none")
        if config.label_every_layer and (not config.labels or config.objective == "ppo"):
            raise ValueError("only a flow policy with labels can be told its label at every layer")
        self.env, self.config, self.bonus, self.generator = env, config, bonus, generator
        self.objective = OBJECTIVES[config.objective]
        self.wrapped = training_env(env, config)
        self.optimizer = optax.multi_transform(
            {"policy": optax.chain(_limited(config), optax.adam(config.learning_rate)),
             "critic": optax.adam(config.learning_rate), **(generator.optimizers() if generator else {})},
            lambda params: {name: name.removesuffix("_label") for name in params})
        self._compiled = jax.jit(self._iteration)

    def start(self, seed):
        """Untrained networks, and robots that begin an episode. Labels begin with equal shares (Section 5.9)."""
        config = self.config
        key_policy, key_critic, key_reset, _, key = jax.random.split(jax.random.PRNGKey(seed), 5)
        env_state = first_states(self.wrapped, config, key_reset)
        sizes = jax.tree.map(lambda x: x.shape[-1], env_state.obs)
        label_size = config.label_dim if config.labels else 0
        memory = self.bonus.start(env_state) if self.bonus else None
        known = self.bonus.known(memory) if self.bonus else None
        known_size = 0 if known is None else known.shape[-1]

        def networks(key, init):
            return jax.vmap(init)(jax.random.split(key, config.labels)) if config.separate else init(key)
        params = {
            "policy": networks(key_policy, lambda key: self.objective.init(
                key, config.network, _pick(sizes, config.policy_obs) + label_size, self.env.action_size)),
            "critic": networks(key_critic, lambda key: flow.init_mlp(
                key, (_pick(sizes, config.critic_obs) + label_size + known_size, *config.critic_hidden, 1))),
        }
        label = None
        if config.labels:
            shape = (config.labels, config.label_dim)
            params["policy_label"] = jax.random.normal(jax.random.fold_in(key_policy, 1), shape)
            params["critic_label"] = jax.random.normal(jax.random.fold_in(key_critic, 1), shape)
            label = draw_labels(jax.random.fold_in(key_reset, 1), self._shares(None), config.num_envs)
        generated = None
        if self.generator:
            params |= self.generator.networks(jax.random.fold_in(key_critic, 2), env_state, known_size)
            generated = self.generator.start(env_state)
        normalizer = running_statistics.init_state(
            jax.tree.map(lambda n: specs.Array((n,), jnp.dtype("float32")), sizes))
        return TrainState(params, self.optimizer.init(params), normalizer, env_state, key, label, memory, generated)

    def iterate(self, state, shares=None, push=None, noise=None):
        """Collects one batch and learns from it. `noise` multiplies the noise of the actions, label by label."""
        return self._compiled(state, self._shares(shares), push, noise)

    def _shares(self, shares):
        k = self.config.labels
        return jnp.asarray([1 / k] * k if shares is None else shares, jnp.float32) if k else None

    def _iteration(self, state, shares, push, noise):
        """Algorithm 1."""
        config = self.config
        key, key_collect, key_update = jax.random.split(state.key, 3)
        (env_state, label, memory, generated), data = self._collect(state, key_collect, shares, push, noise)
        last = env_state.obs, label, self.bonus.known(memory) if self.bonus else None
        after = following((data["obs"], data["label"], data["known"]), last, config.unroll_length)
        if self.generator is not None:
            generated, data = self.generator.finish(generated, data, state.params, state.normalizer)
        normalizer = running_statistics.update(state.normalizer, data["obs"])
        chunks = split_chunks(data, config.unroll_length)

        def minibatch(carry, index):
            params, opt_state = carry
            batch, batch_after = jax.tree.map(lambda x: x[index], (chunks, after))
            grads = jax.grad(self._loss)(params, normalizer, batch, batch_after)
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), None

        def update(carry, key):
            order = jax.random.permutation(key, config.batch_size * config.num_minibatches)
            return jax.lax.scan(minibatch, carry, order.reshape(config.num_minibatches, -1))

        (params, opt_state), _ = jax.lax.scan(update, (state.params, state.opt_state),
                                              jax.random.split(key_update, config.num_updates))
        return TrainState(params, opt_state, normalizer, env_state, key, label, memory, generated)

    def _collect(self, state, key, shares, push, noise):
        """Lines 1 to 8: what the robots carry on with, and the rows (T, B) that are learned from."""
        config = self.config

        def step(carry, key):
            env_state, label, memory, generated = carry
            key_noise, key_tau, key_eps = jax.random.split(key, 3)
            drawn = jax.random.normal(key_noise, (config.num_envs, self.env.action_size))
            drawn = drawn if noise is None else drawn * noise[label][:, None]
            action = act(state.params, state.normalizer, config, env_state.obs, drawn, label)
            pairs = (config.num_envs, config.num_pairs)
            tau = self.objective.sample_tau(key_tau, pairs, config.flow)
            eps = jax.random.normal(key_eps, (*pairs, self.env.action_size))
            old_loss = self._matching_loss(state.params, state.normalizer, env_state.obs, label, action, tau, eps)
            nxt = self.wrapped.step(env_state, jnp.tanh(action))
            truncation = nxt.info["truncation"]
            row = {"obs": env_state.obs, "action": action, "tau": tau, "eps": eps,
                   "old_loss": old_loss, "reward": nxt.reward, "truncation": truncation,
                   "termination": nxt.done * (1 - truncation), "label": label, "known": None,
                   "generated": None}
            if self.bonus is not None:
                row["known"] = self.bonus.known(memory)
                memory, row["bonus"] = self.bonus.step(memory, nxt, label, push)
            if self.generator is not None:
                generated, row["generated"] = self.generator.step(generated, nxt, label)
            if label is not None:
                fresh = draw_labels(jax.random.fold_in(key, 1), shares, config.num_envs)
                label = jnp.where(nxt.done > 0, fresh, label)
            return (nxt, label, memory, generated), row
        return jax.lax.scan(step, (state.env_state, state.label, state.memory, state.generated),
                            jax.random.split(key, config.steps_per_iteration // config.num_envs))

    def _loss(self, params, normalizer, batch, after):
        """The policy's loss, the critic's, and what a generator adds, for a minibatch of chunks (B, T)."""
        config = self.config
        new_loss = self._matching_loss(params, normalizer, batch["obs"], batch["label"], batch["action"], batch["tau"],
                                       batch["eps"])
        values = self._value(params, normalizer, batch["obs"], batch["label"], batch["known"])
        targets, advantage = self._targets(params, normalizer, batch, values, after)
        error = (targets - values) * (1 - batch["truncation"])
        others = 0.0
        if self.generator is not None:
            advantage, others = self.generator.learn(params, normalizer, batch, after, advantage)
        total = (self.objective.policy_loss(batch["old_loss"], new_loss, advantage, config.limits)
                 + config.value_coef * jnp.mean(error**2)) + others
        if config.entropy_cost:
            total -= config.entropy_cost * jnp.mean(_ask_policy(
                self.objective.entropy, params, normalizer, config, batch["obs"], batch["label"],
                batch["eps"][..., 0, :]))
        return total

    def _targets(self, params, normalizer, batch, values, after):
        """What the critic is fitted to, and the advantages, normalized."""
        config = self.config
        truncation, termination = batch["truncation"], batch["termination"]
        bonus = None if self.bonus is None else batch["bonus"]
        reward = rewards.trained_on(batch["reward"], config.reward_scaling, bonus, truncation, values)
        if bonus is not None:
            truncation, termination = jnp.zeros_like(truncation), termination + truncation
        targets, advantage = compute_gae(truncation.T, termination.T, reward.T, values.T,
                                         self._value(params, normalizer, *after), config.gae_lambda, config.discount)
        advantage = ((advantage - advantage.mean()) / (advantage.std() + 1e-8)).T
        return targets.T, advantage

    def _matching_loss(self, params, normalizer, obs, label, action, tau, eps):
        return _ask_policy(self.objective.matching_loss, params, normalizer, self.config, obs, label, action, tau, eps)

    def _value(self, params, normalizer, obs, label, known):
        """V(s, k). `known` is what the bonus tells the critic beside, or None."""
        obs = _pick(running_statistics.normalize(obs, normalizer), self.config.critic_obs)
        obs = _labeled(obs, params, "critic_label", label)
        obs = obs if known is None else jnp.concatenate([obs, known], axis=-1)
        return _own(params["critic"], label, self.config,
                    lambda network: flow.mlp(network, self.config.flow.activation, obs))[..., 0]


def train(env, config, seed, progress=lambda point: None, eval_env=None, keep=None):
    """Trains on `env`. The learning curve is scored on `eval_env` if one is given. `keep(point, (params, normalizer))`,
    if given, gets every point of the curve as it is made, with the parameters that it was scored with."""
    scored = eval_env or env
    key_eval = evaluation_key(seed)
    start = time.perf_counter()
    trainer = Trainer(env, config)
    state = trainer.start(seed)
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
        if keep:
            keep(curve[-1], (state.params, state.normalizer))
    return Result(curve, state.params, state.normalizer)
