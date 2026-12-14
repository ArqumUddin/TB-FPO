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
    settings: type = flow.FlowSettings
    init: typing.Callable = flow.init
    act: typing.Callable = flow.integrate
    entropy: typing.Callable | None = None


OBJECTIVES = {"fpopp": Objective(flow.matching_loss, policy_loss, sample_tau),
              "fpo": Objective(fpo.matching_loss, fpo.policy_loss, fpo.sample_tau),
              "ppo": Objective(gaussian.surprise, fpo.policy_loss, sample_tau, gaussian.Settings, gaussian.init,
                               gaussian.act, gaussian.entropy)}


@dataclasses.dataclass(frozen=True)
class Config:
    """Settings of a learner. A chunk is `unroll_length` steps, and `batch_size` counts the chunks of a minibatch."""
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


def following_obs(obs, unroll):
    """The observation after each chunk, from T + 1 rows, in split_chunks order."""
    return jax.tree.map(lambda x: x[unroll::unroll].reshape(-1, *x.shape[2:]), obs)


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


def _policy_input(params, normalizer, config, obs, label):
    obs = _pick(running_statistics.normalize(obs, normalizer), config.policy_obs)
    return _labeled(obs, params, "policy_label", label)


def act(params, normalizer, config, obs, noise, label=None):
    """The action before squashing. Zero noise gives the deterministic policy."""
    inputs = _policy_input(params, normalizer, config, obs, label)
    return _own(params["policy"], label, config,
                lambda network: OBJECTIVES[config.objective].act(network, config.flow, inputs, noise))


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


def _make_iteration(env, config, optimizer, bonus=None, generator=None):
    steps_per_env = config.steps_per_iteration // config.num_envs
    objective = OBJECTIVES[config.objective]

    def value(params, obs, label, known):
        obs = _labeled(_pick(obs, config.critic_obs), params, "critic_label", label)
        obs = obs if known is None else jnp.concatenate([obs, known], axis=-1)
        return _own(params["critic"], label, config,
                    lambda network: flow.mlp(network, config.flow.activation, obs))[..., 0]

    def fit(params, normalizer, obs, label, action, tau, eps):
        inputs = _policy_input(params, normalizer, config, obs, label)
        return _own(params["policy"], label, config,
                    lambda network: objective.matching_loss(network, config.flow, inputs, action, tau, eps))

    def collect(state, key, shares, push, noise):
        def step(carry, key):
            env_state, label, memory, generated = carry
            key_noise, key_tau, key_eps = jax.random.split(key, 3)
            shape = (config.num_envs, env.action_size)
            drawn = jax.random.normal(key_noise, shape)
            drawn = drawn if noise is None else drawn * noise[label][:, None]
            action = act(state.params, state.normalizer, config, env_state.obs, drawn, label)
            pairs = (config.num_envs, config.num_pairs)
            tau = objective.sample_tau(key_tau, pairs, config.flow)
            eps = jax.random.normal(key_eps, (*pairs, env.action_size))
            old_loss = fit(state.params, state.normalizer, env_state.obs, label, action, tau, eps)
            nxt = env.step(env_state, jnp.tanh(action))
            truncation = nxt.info["truncation"]
            row = {"obs": env_state.obs, "action": action, "tau": tau, "eps": eps,
                   "old_loss": old_loss, "reward": nxt.reward, "truncation": truncation,
                   "termination": nxt.done * (1 - truncation), "label": label, "known": None,
                   "generated": None}
            if bonus is not None:
                row["known"] = bonus.known(memory)
                memory, row["bonus"] = bonus.step(memory, nxt, label, push)
            if generator is not None:
                generated, row["generated"] = generator.step(generated, nxt, label)
            if label is not None:
                fresh = draw_labels(jax.random.fold_in(key, 1), shares, config.num_envs)
                label = jnp.where(nxt.done > 0, fresh, label)
            return (nxt, label, memory, generated), row
        return jax.lax.scan(step, (state.env_state, state.label, state.memory, state.generated),
                            jax.random.split(key, steps_per_env))

    def loss(params, normalizer, batch, after):
        new_loss = fit(params, normalizer, batch["obs"], batch["label"], batch["action"], batch["tau"], batch["eps"])
        values = value(params, running_statistics.normalize(batch["obs"], normalizer), batch["label"], batch["known"])
        obs_after, *told_after = after
        reward, truncation, termination = (batch[k] for k in ("reward", "truncation", "termination"))
        reward = reward * config.reward_scaling
        if bonus is not None:
            extra = batch["bonus"] * config.reward_scaling
            reward = jnp.where(truncation > 0, values, reward) + extra
            truncation, termination = jnp.zeros_like(truncation), termination + truncation
        targets, advantage = compute_gae(
            truncation.T, termination.T, reward.T, values.T,
            value(params, running_statistics.normalize(obs_after, normalizer), *told_after),
            config.gae_lambda, config.discount)
        advantage = ((advantage - advantage.mean()) / (advantage.std() + 1e-8)).T
        error = (targets.T - values) * (1 - batch["truncation"])
        others = 0.0
        if generator is not None:
            advantage, others = generator.learn(params, normalizer, batch, after, advantage)
        total = (objective.policy_loss(batch["old_loss"], new_loss, advantage, config.limits)
                 + config.value_coef * jnp.mean(error**2)) + others
        if config.entropy_cost:
            inputs = _policy_input(params, normalizer, config, batch["obs"], batch["label"])
            total -= config.entropy_cost * jnp.mean(_own(
                params["policy"], batch["label"], config,
                lambda network: objective.entropy(network, config.flow, inputs, batch["eps"][..., 0, :])))
        return total

    def iteration(state, shares, push, noise):
        key, key_collect, key_update = jax.random.split(state.key, 3)
        (env_state, label, memory, generated), data = collect(state, key_collect, shares, push, noise)
        last = env_state.obs, label, bonus.known(memory) if bonus else None
        after = following_obs(jax.tree.map(lambda x, last: jnp.concatenate([x, last[None]]),
                                           (data["obs"], data["label"], data["known"]), last), config.unroll_length)
        if generator is not None:
            generated, data = generator.finish(generated, data, state.params, state.normalizer)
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
        return TrainState(params, opt_state, normalizer, env_state, key, label, memory, generated)

    return iteration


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


class Trainer:
    """FPO++ in pieces: `start`, then `iterate` as often as wanted, with a look at the policy in between."""

    def __init__(self, env, config, bonus=None, generator=None):
        if config.separate and not config.labels:
            raise ValueError("separate networks belong to labels, and there are none")
        self.env, self.config, self.bonus, self.generator = env, config, bonus, generator
        self.wrapped = training_env(env, config)
        self.optimizer = optax.multi_transform(
            {"policy": optax.chain(_limited(config), optax.adam(config.learning_rate)),
             "critic": optax.adam(config.learning_rate), **(generator.optimizers() if generator else {})},
            lambda params: {name: name.removesuffix("_label") for name in params})
        self._iteration = jax.jit(_make_iteration(self.wrapped, config, self.optimizer, bonus, generator))

    def start(self, seed, shares=None):
        config = self.config
        key_policy, key_critic, key_reset, _, key = jax.random.split(jax.random.PRNGKey(seed), 5)
        env_state = first_states(self.wrapped, config, key_reset)
        sizes = jax.tree.map(lambda x: x.shape[-1], env_state.obs)
        extra = config.label_dim if config.labels else 0
        memory = self.bonus.start(env_state) if self.bonus else None
        known = self.bonus.known(memory) if self.bonus else None
        told = extra + (0 if known is None else known.shape[-1])

        def networks(key, init):
            return jax.vmap(init)(jax.random.split(key, config.labels)) if config.separate else init(key)
        params = {
            "policy": networks(key_policy, lambda key: OBJECTIVES[config.objective].init(
                key, config.flow, _pick(sizes, config.policy_obs) + extra, self.env.action_size)),
            "critic": networks(key_critic, lambda key: flow.init_mlp(
                key, (_pick(sizes, config.critic_obs) + told, *config.critic_hidden, 1))),
        }
        label = None
        if config.labels:
            shape = (config.labels, config.label_dim)
            params["policy_label"] = jax.random.normal(jax.random.fold_in(key_policy, 1), shape)
            params["critic_label"] = jax.random.normal(jax.random.fold_in(key_critic, 1), shape)
            label = draw_labels(jax.random.fold_in(key_reset, 1), self._shares(shares), config.num_envs)
        generated = None
        if self.generator:
            params |= self.generator.networks(jax.random.fold_in(key_critic, 2), env_state, told - extra)
            generated = self.generator.start(env_state)
        normalizer = running_statistics.init_state(
            jax.tree.map(lambda n: specs.Array((n,), jnp.dtype("float32")), sizes))
        return TrainState(params, self.optimizer.init(params), normalizer, env_state, key, label, memory, generated)

    def iterate(self, state, shares=None, push=None, noise=None):
        """Collects one batch and learns from it. `noise` multiplies the noise of the actions."""
        return self._iteration(state, self._shares(shares), push, noise)

    def _shares(self, shares):
        """Labels have equal shares unless told otherwise (Section 5.9)."""
        k = self.config.labels
        return jnp.asarray([1 / k] * k if shares is None else shares, jnp.float32) if k else None


def train(env, config, seed, progress=lambda point: None, eval_env=None):
    """Trains on `env`. The learning curve is scored on `eval_env` if one is given."""
    scored = eval_env or env
    key_eval = jax.random.split(jax.random.PRNGKey(seed), 5)[3]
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
    return Result(curve, state.params, state.normalizer)
