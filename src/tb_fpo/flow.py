"""The flow policy: how it turns noise into an action, and how well it fits one.

Flow time tau runs from 0 (noise) to 1 (action), as in Section 3.3 of the proposal.
The FPO++ authors' code runs it the other way, with t = 1 - tau.
"""

import dataclasses

import jax
import jax.numpy as jnp

ACTIVATIONS = {"elu": jax.nn.elu, "silu": jax.nn.silu, "relu": jax.nn.relu}


@dataclasses.dataclass(frozen=True)
class FlowSettings:
    hidden: tuple[int, ...]
    activation: str
    output_scale: float
    flow_steps: int
    embed_dim: int = 8


def init_mlp(key, sizes):
    init = jax.nn.initializers.lecun_uniform()
    keys = jax.random.split(key, len(sizes) - 1)
    return [{"w": init(k, (n, m)), "b": jnp.zeros(m)} for k, n, m in zip(keys, sizes, sizes[1:])]


def mlp(params, activation, x):
    for layer in params[:-1]:
        x = ACTIVATIONS[activation](x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


def init(key, settings, obs_size, action_size):
    return init_mlp(key, (obs_size + settings.embed_dim + action_size, *settings.hidden, action_size))


def _embed(t, dim):
    angles = t[..., None] * 2.0 ** jnp.arange(dim // 2)
    return jnp.concatenate([jnp.cos(angles), jnp.sin(angles)], axis=-1)


def velocity(params, settings, obs, a, tau):
    """v(a, tau; s), the direction in which a partly formed action moves."""
    # The network itself keeps the authors' convention: it sees the remaining
    # noise level and predicts noise minus action. Released weights and loss
    # values then carry over unchanged, and only the sign is flipped here.
    inputs = jnp.concatenate([obs, _embed(1.0 - tau, settings.embed_dim), a], axis=-1)
    return -settings.output_scale * mlp(params, settings.activation, inputs)


def integrate(params, settings, obs, noise):
    """The action that `noise` is carried to. Zero noise is zero-sampling."""
    step = 1.0 / settings.flow_steps

    def euler(a, tau):
        tau = jnp.broadcast_to(tau, a.shape[:-1])
        return a + step * velocity(params, settings, obs, a, tau), None

    return jax.lax.scan(euler, noise, jnp.arange(settings.flow_steps) * step)[0]


def matching_loss(params, settings, obs, action, tau, noise):
    """The fit of the policy to each action, one value per stored pair.

    obs (..., O) and action (..., A) hold one row per action. tau (..., N) and
    noise (..., N, A) hold its N stored pairs. Returns (..., N).
    """
    action = jnp.broadcast_to(action[..., None, :], noise.shape)
    obs = jnp.broadcast_to(obs[..., None, :], (*tau.shape, obs.shape[-1]))
    a = tau[..., None] * action + (1.0 - tau[..., None]) * noise
    error = velocity(params, settings, obs, a, tau) - (action - noise)
    # The proposal writes the plain sum of squares. The authors divide it by the
    # square root of the action size, which keeps one clip range usable across
    # robots. Their scale is kept because the clip value comes from them too.
    return jnp.sum(error**2, axis=-1) / action.shape[-1] ** 0.5
