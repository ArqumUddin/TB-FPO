"""TRPO (Schulman et al. 2015) beside PPO: PPO's Gaussian policy on normalized observations, moved by a natural gradient
step whose mean KL stays within a limit, with a critic that is fitted by itself."""

import dataclasses
import math
import time
import typing

import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo.losses import compute_gae
from jax.flatten_util import ravel_pytree

from src import rewards
from src.behavior import evaluation
from src.learners import flow, fpopp, gaussian


@dataclasses.dataclass(frozen=True)
class Config:
    """Settings of TRPO. An iteration collects `unroll_length` steps of each of the `num_envs` robots, takes one step of
    the policy on them, and fits the critic to them."""
    policy_hidden: tuple[int, ...]
    value_hidden: tuple[int, ...]
    activation: str
    max_kl: float
    cg_iters: int
    cg_damping: float
    backtrack_ratio: float
    backtrack_steps: int
    value_learning_rate: float
    value_epochs: int
    value_minibatches: int
    discounting: float
    gae_lambda: float
    reward_scaling: float
    num_envs: int
    unroll_length: int
    staggered: bool
    num_timesteps: int
    num_evals: int
    num_eval_envs: int
    episode_length: int
    policy_obs: str | None = None
    critic_obs: str | None = None

    def __post_init__(self):
        if self.steps_per_iteration % self.value_minibatches:
            raise ValueError("num_envs * unroll_length must be a multiple of value_minibatches")

    @property
    def steps_per_iteration(self):
        return self.num_envs * self.unroll_length

    @property
    def network(self):
        return gaussian.Settings(self.policy_hidden, self.activation)


def config_from_dict(settings):
    """Settings as read from YAML, where lists stand in for tuples."""
    return Config(**{**settings, "policy_hidden": tuple(settings["policy_hidden"]),
                     "value_hidden": tuple(settings["value_hidden"])})


def distribution(params, settings, obs):
    """The mean and deviation of the Gaussian before squashing, made as `gaussian.act` makes them."""
    mean, raw = jnp.split(flow.mlp(params, settings.activation, obs), 2, axis=-1)
    return mean, jax.nn.softplus(raw) + gaussian.MIN_DEVIATION


def log_density(mean, deviation, action):
    """log pi(a|s) of each action before squashing. The squashing would add the same to the old and the new policy."""
    density = -0.5 * ((action - mean) / deviation) ** 2 - jnp.log(deviation) - 0.5 * math.log(2 * math.pi)
    return density.sum(axis=-1)


def kl(mean_0, deviation_0, mean_1, deviation_1):
    """KL(N0 || N1) of two diagonal Gaussians, one value per row."""
    return jnp.sum(jnp.log(deviation_1 / deviation_0)
                   + (deviation_0**2 + (mean_0 - mean_1) ** 2) / (2 * deviation_1**2) - 0.5, axis=-1)


def conjugate_gradient(product, b, iters):
    """x with A x = b after `iters` steps of conjugate gradient, where `product(v)` is A v for a symmetric positive
    definite A. A direction of no curvature, or a residual that is already zero, ends the progress."""
    def step(_, carry):
        x, r, p, rr = carry
        z = product(p)
        pz = p @ z
        alpha = jnp.where(pz > 0, rr / pz, 0.0)
        x, r = x + alpha * p, r - alpha * z
        rr_new = r @ r
        return x, r, r + jnp.where(rr > 0, rr_new / rr, 0.0) * p, rr_new

    return jax.lax.fori_loop(0, iters, step, (jnp.zeros_like(b), b, b, b @ b))[0]


def fisher_product(distribution, flat):
    """v -> F v at the policy `flat`, as the Hessian of the mean KL from it (Schulman et al. 2015, Appendix C).
    `distribution(flat)` gives the mean and deviation of every row of the batch."""
    old = jax.lax.stop_gradient(distribution(flat))
    gradient = jax.grad(lambda new: jnp.mean(kl(*old, *distribution(new))))
    return lambda vector: jax.jvp(gradient, (flat,), (vector,))[1]


class Step(typing.NamedTuple):
    """Where a line search ended: the parameters, their mean KL from where it began, the surrogate's gain, and the
    share of the full step that was taken, 0 if none was accepted."""
    flat: jax.Array
    kl: jax.Array
    gain: jax.Array
    fraction: jax.Array


def line_search(measure, flat, full_step, config):
    """The longest of full_step * backtrack_ratio^j, j < backtrack_steps, whose mean KL is within max_kl and whose
    surrogate is higher than at `flat`, or no step if none is. `measure(flat)` gives the mean KL and the surrogate."""
    fractions = config.backtrack_ratio ** jnp.arange(config.backtrack_steps)
    kls, surrogates = jax.vmap(lambda fraction: measure(flat + fraction * full_step))(fractions)
    gains = surrogates - measure(flat)[1]
    fine = (kls <= config.max_kl) & (gains > 0)
    first, found = jnp.argmax(fine), fine.any()
    taken = jnp.where(found, fractions[first], 0.0)
    return Step(flat + taken * full_step, jnp.where(found, kls[first], 0.0), jnp.where(found, gains[first], 0.0),
                taken)


def policy_step(distribution, flat, action, advantage, config):
    """One update of the policy `flat`: the natural gradient of the surrogate by conjugate gradient, scaled so that
    the quadratic model of the mean KL is max_kl, then the line search. Old is the policy at `flat`."""
    old_mean, old_deviation = jax.lax.stop_gradient(distribution(flat))
    old_density = log_density(old_mean, old_deviation, action)

    def measure(new):
        mean, deviation = distribution(new)
        ratio = jnp.exp(log_density(mean, deviation, action) - old_density)
        return jnp.mean(kl(old_mean, old_deviation, mean, deviation)), jnp.mean(ratio * advantage)

    gradient = jax.grad(lambda new: measure(new)[1])(flat)
    fisher = fisher_product(distribution, flat)
    damped = lambda vector: fisher(vector) + config.cg_damping * vector
    direction = conjugate_gradient(damped, gradient, config.cg_iters)
    curvature = direction @ damped(direction)
    scale = jnp.where(curvature > 0, jnp.sqrt(2 * config.max_kl / curvature), 0.0)
    return line_search(measure, flat, scale * direction, config)


class TrainState(typing.NamedTuple):
    """All that training goes on from, and the mean KL and share of the full step of the last policy step."""
    params: dict
    opt_state: typing.Any
    normalizer: typing.Any
    env_state: typing.Any
    key: jax.Array
    kl: jax.Array
    fraction: jax.Array


def _inputs(normalizer, obs, name):
    obs = running_statistics.normalize(obs, normalizer)
    return obs if name is None else obs[name]


class Trainer:
    """TRPO in pieces, as `fpopp.Trainer`: `start`, then `iterate` as often as wanted."""

    def __init__(self, env, config):
        self.env, self.config = env, config
        self.wrapped = fpopp.training_env(env, config)
        self.optimizer = optax.adam(config.value_learning_rate)
        self._compiled = jax.jit(self._iteration)

    def start(self, seed):
        """Untrained networks, and robots that begin an episode."""
        config = self.config
        key_policy, key_critic, key_reset, _, key = jax.random.split(jax.random.PRNGKey(seed), 5)
        env_state = fpopp.first_states(self.wrapped, config, key_reset)
        sizes = jax.tree.map(lambda x: x.shape[-1], env_state.obs)
        size = lambda name: sizes if name is None else sizes[name]
        params = {"policy": gaussian.init(key_policy, config.network, size(config.policy_obs), self.env.action_size),
                  "critic": flow.init_mlp(key_critic, (size(config.critic_obs), *config.value_hidden, 1))}
        normalizer = running_statistics.init_state(
            jax.tree.map(lambda n: specs.Array((n,), jnp.dtype("float32")), sizes))
        return TrainState(params, self.optimizer.init(params["critic"]), normalizer, env_state, key, jnp.zeros(()),
                          jnp.zeros(()))

    def iterate(self, state):
        """Collects one batch and learns from it."""
        return self._compiled(state)

    def _iteration(self, state):
        config = self.config
        key, key_collect, key_critic = jax.random.split(state.key, 3)
        env_state, data = self._collect(state, key_collect)
        normalizer = running_statistics.update(state.normalizer, data["obs"])
        value = lambda obs: self._value(state.params["critic"], normalizer, obs)
        reward = rewards.trained_on(data["reward"], config.reward_scaling)
        targets, advantage = compute_gae(data["truncation"], data["termination"], reward, value(data["obs"]),
                                         value(env_state.obs), config.gae_lambda, config.discounting)
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        flat, unravel = ravel_pytree(state.params["policy"])
        step = policy_step(lambda new: self._distribution(unravel(new), normalizer, data["obs"]), flat,
                           data["action"], advantage, config)
        critic, opt_state = self._fit_critic(state.params["critic"], state.opt_state, normalizer, data, targets,
                                             key_critic)
        return TrainState({"policy": unravel(step.flat), "critic": critic}, opt_state, normalizer, env_state, key,
                          step.kl, step.fraction)

    def _collect(self, state, key):
        """`unroll_length` steps of every robot, as rows (T, B), and what the robots carry on with."""
        def step(env_state, key):
            mean, deviation = self._distribution(state.params["policy"], state.normalizer, env_state.obs)
            action = mean + deviation * jax.random.normal(key, mean.shape)
            nxt = self.wrapped.step(env_state, jnp.tanh(action))
            truncation = nxt.info["truncation"]
            return nxt, {"obs": env_state.obs, "action": action, "reward": nxt.reward, "truncation": truncation,
                         "termination": nxt.done * (1 - truncation)}

        return jax.lax.scan(step, state.env_state, jax.random.split(key, self.config.unroll_length))

    def _fit_critic(self, critic, opt_state, normalizer, data, targets, key):
        """Adam on the squared error to the lambda-returns, `value_epochs` times over the batch in shuffled parts."""
        config = self.config
        rows = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (data["obs"], targets, data["truncation"]))

        def loss(critic, obs, target, truncation):
            return jnp.mean(((target - self._value(critic, normalizer, obs)) * (1 - truncation)) ** 2)

        def minibatch(carry, index):
            critic, opt_state = carry
            grads = jax.grad(loss)(critic, *jax.tree.map(lambda x: x[index], rows))
            updates, opt_state = self.optimizer.update(grads, opt_state)
            return (optax.apply_updates(critic, updates), opt_state), None

        def epoch(carry, key):
            order = jax.random.permutation(key, config.steps_per_iteration)
            return jax.lax.scan(minibatch, carry, order.reshape(config.value_minibatches, -1))

        return jax.lax.scan(epoch, (critic, opt_state), jax.random.split(key, config.value_epochs))[0]

    def _distribution(self, policy, normalizer, obs):
        return distribution(policy, self.config.network, _inputs(normalizer, obs, self.config.policy_obs))

    def _value(self, critic, normalizer, obs):
        return flow.mlp(critic, self.config.activation, _inputs(normalizer, obs, self.config.critic_obs))[..., 0]


def policy(env, settings, params, noise_scale=0.0):
    """The trained policy as act(obs, key) from (parameters, normalizer), zero-sampled unless given a noise scale."""
    config = config_from_dict(settings)
    params, normalizer = params

    def act(obs, key):
        mean, deviation = distribution(params["policy"], config.network, _inputs(normalizer, obs, config.policy_obs))
        return jnp.tanh(mean + noise_scale * deviation * jax.random.normal(key, mean.shape))
    return act


def train(env, settings, seed, progress=lambda point: None, eval_env=None, keep=None):
    """Trains on `env` and returns the learning curve, scored on `eval_env` if given, and (parameters, normalizer).
    `keep(point, (parameters, normalizer))`, if given, gets every point of the curve as it is made, with what it was
    scored with."""
    config, scored = config_from_dict(settings), eval_env or env
    key_eval, start = fpopp.evaluation_key(seed), time.perf_counter()
    trainer = Trainer(env, config)
    state = trainer.start(seed)
    returns = jax.jit(lambda trained, key: [
        evaluation.returns(scored, policy(scored, settings, trained, scale), key, config.num_eval_envs,
                           config.episode_length) for scale in (0.0, 1.0)])
    total = config.num_timesteps // config.steps_per_iteration
    curve, done = [], 0
    for target in np.linspace(0, total, config.num_evals).round().astype(int):
        for _ in range(target - done):
            state = trainer.iterate(state)
        done, trained = int(target), (state.params, state.normalizer)
        episode, sampled = map(np.asarray, returns(trained, jax.random.fold_in(key_eval, done)))
        curve.append({"steps": done * config.steps_per_iteration, "seconds": time.perf_counter() - start,
                      "return": float(episode.mean()), "return_std": float(episode.std()),
                      "sampled_return": float(sampled.mean())})
        progress(curve[-1])
        if keep:
            keep(curve[-1], trained)
    return curve, trained
