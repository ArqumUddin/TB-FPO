"""The Gaussian PPO baseline: Brax's PPO, as Playground runs it."""

import functools
import time

from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks
from brax.training.agents.ppo import train as brax_ppo
from mujoco_playground import wrapper

_NETWORK = {"policy_hidden": "policy_hidden_layer_sizes", "value_hidden": "value_hidden_layer_sizes",
            "policy_obs": "policy_obs_key", "critic_obs": "value_obs_key"}


def _factory(settings):
    shapes = {theirs: settings[ours] for ours, theirs in _NETWORK.items() if ours in settings}
    shapes = {k: tuple(v) if isinstance(v, list) else v for k, v in shapes.items()}
    return functools.partial(networks.make_ppo_networks, **shapes)


def train(env, settings, seed, progress=lambda point: None, eval_env=None, keep=None):
    """Returns the learning curve, scored on `eval_env` if given, and the trained parameters. `keep(point, params)`, if
    given, gets every point of the curve after training, with the parameters that the point was scored with."""
    curve, start, scored = [], time.perf_counter(), {}

    def record(steps, metrics):
        curve.append({"steps": int(steps), "seconds": time.perf_counter() - start,
                      "return": float(metrics["eval/episode_reward"]),
                      "return_std": float(metrics["eval/episode_reward_std"])})
        progress(curve[-1])

    def hold(steps, make_policy, params):
        if keep:
            scored[int(steps)] = params

    _, params, _ = brax_ppo.train(
        environment=env, eval_env=eval_env or env, seed=seed, progress_fn=record, policy_params_fn=hold,
        wrap_env_fn=wrapper.wrap_for_brax_training, network_factory=_factory(settings),
        **{k: v for k, v in settings.items() if k not in _NETWORK})
    if keep:
        for point in curve:
            keep(point, scored[point["steps"]])
    return curve, params


def policy(env, settings, params):
    """The trained policy without its exploration noise."""
    normalize = running_statistics.normalize if settings.get("normalize_observations") else lambda x, _: x
    network = _factory(settings)(env.observation_size, env.action_size, preprocess_observations_fn=normalize)
    act = networks.make_inference_fn(network)(params, deterministic=True)
    return lambda obs, key: act(obs, key)[0]
