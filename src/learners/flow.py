"""The flow policy: how it turns noise into an action, and how well it fits one."""

import dataclasses

import jax
import jax.numpy as jnp

ACTIVATIONS = {"elu": jax.nn.elu, "silu": jax.nn.silu, "relu": jax.nn.relu}


@dataclasses.dataclass(frozen=True)
class FlowSettings:
    """`repeated` is how many of the last inputs of the observation every layer after the first is given again."""
    hidden: tuple[int, ...]
    activation: str
    output_scale: float
    flow_steps: int
    embed_dim: int = 8
    repeated: int = 0


def init_mlp(key, sizes, repeated=0):
    """Layers of the given widths. Every layer after the first has `repeated` more inputs, for what `mlp` repeats."""
    init = jax.nn.initializers.lecun_uniform()
    keys = jax.random.split(key, len(sizes) - 1)
    inputs = [sizes[0], *(n + repeated for n in sizes[1:-1])]
    return [{"w": init(k, (n, m)), "b": jnp.zeros(m)} for k, n, m in zip(keys, inputs, sizes[1:])]


def mlp(params, activation, x, repeated=None):
    """The network's output. `repeated`, if given, is put beside the input of every layer after the first."""
    for layer in params[:-1]:
        x = ACTIVATIONS[activation](x @ layer["w"] + layer["b"])
        if repeated is not None:
            x = jnp.concatenate([x, repeated], axis=-1)
    return x @ params[-1]["w"] + params[-1]["b"]


def init(key, settings, obs_size, action_size):
    return init_mlp(key, (obs_size + settings.embed_dim + action_size, *settings.hidden, action_size),
                    settings.repeated)


def _embed(t, dim):
    angles = t[..., None] * 2.0 ** jnp.arange(dim // 2)
    return jnp.concatenate([jnp.cos(angles), jnp.sin(angles)], axis=-1)


def velocity(params, settings, obs, a, tau):
    """v(a, tau; s), the direction in which a partly formed action moves."""
    inputs = jnp.concatenate([obs, _embed(1.0 - tau, settings.embed_dim), a], axis=-1)
    repeated = obs[..., obs.shape[-1] - settings.repeated:] if settings.repeated else None
    return -settings.output_scale * mlp(params, settings.activation, inputs, repeated)


def integrate(params, settings, obs, noise):
    """The action that `noise` is carried to. Zero noise is zero-sampling."""
    step = 1.0 / settings.flow_steps

    def euler(a, tau):
        tau = jnp.broadcast_to(tau, a.shape[:-1])
        return a + step * velocity(params, settings, obs, a, tau), None

    return jax.lax.scan(euler, noise, jnp.arange(settings.flow_steps) * step)[0]


def matching_loss(params, settings, obs, action, tau, noise):
    """The fit of the policy to each action, one value per stored pair (..., N) of `tau` and `noise`."""
    action = jnp.broadcast_to(action[..., None, :], noise.shape)
    obs = jnp.broadcast_to(obs[..., None, :], (*tau.shape, obs.shape[-1]))
    a = tau[..., None] * action + (1.0 - tau[..., None]) * noise
    error = velocity(params, settings, obs, a, tau) - (action - noise)
    return jnp.sum(error**2, axis=-1) / action.shape[-1] ** 0.5
