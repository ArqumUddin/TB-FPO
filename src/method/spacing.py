"""The push that keeps labels apart (Section 5.2) and its two phases, explore and settle (Section 5.3)."""

import typing

import jax
import jax.numpy as jnp

from src import rewards
from src.behavior import features


def kernel(x, h):
    return jnp.exp(-(x**2) / (2 * h**2))


class Push(typing.NamedTuple):
    """Who is wanted where, and at what price: one row per label, and the running means of what each does. If
    `follow`, the ring is centred on the favorite's running mean wherever that goes."""

    center: jax.Array
    radius: jax.Array
    crowd: jax.Array
    weight: jax.Array
    means: jax.Array
    favorite: jax.Array
    h: jax.Array
    follow: jax.Array


def _fellows(label, push):
    """Which labels are the other challengers, one row per row of `label`."""
    labels = jnp.arange(len(push.means))
    return (labels != jnp.asarray(label)[..., None]) & (labels != push.favorite)


def charge(z, label, push):
    """The spacing term P_label(z): the ring, and `crowd` times the sum over the fellows. Between 0 and K - 1, or
    between 0 and 2 with the crowd averaged (`explore` with `fellows`). One value per row of z."""
    center = push.center[label]
    away = 1 - kernel(features.distance(z, center) - push.radius[label], push.h)
    near = kernel(features.distance(z[..., None, :], push.means), push.h) * _fellows(label, push)
    return jnp.where(_known(center), away, 0.0) + push.crowd[label] * near.sum(axis=-1)


def slope(z, label, push):
    """The gradient of `charge` at z, one row per row of z."""
    def of_kernel(other, radius):
        D = features.distance(z[..., None, :], other)
        D = jnp.where((D > 0) & _known(other), D, jnp.inf)
        d = z.shape[-1]
        steep = jnp.where(jnp.isfinite(D), -kernel(D - radius, push.h) * (D - radius) / (push.h**2 * d * D), 0.0)
        return steep[..., None] * jnp.where(_known(other)[..., None], z[..., None, :] - other, 0.0)
    away = -of_kernel(push.center[label][..., None, :], push.radius[label][..., None])[..., 0, :]
    near = of_kernel(push.means, 0.0) * _fellows(label, push)[..., None]
    return away + push.crowd[label][..., None] * near.sum(axis=-2)


def _known(z):
    return jnp.isfinite(z).all(axis=-1)


def _behavior(z, spread):
    """features.behavior gives z = 0 to a policy that has none. Only its spread says so."""
    z = jnp.asarray(z, jnp.float32)
    return jnp.where(jnp.isfinite(jnp.asarray(spread))[:, None], z, jnp.inf)


def explore(z, spread, favorite, rho, beta, beta_epsilon, targets=None, follow=False, fellows=None):
    """Challengers spread out at distance rho from the favorite, which is tied to its own behavior. With `follow` the
    ring moves with the favorite's running mean, and the favorite stays tied to where it began. With `fellows`, the
    number of living challengers besides each one, the crowd is their mean and the ring and the crowd weigh half each:
    the weight is beta / 2 and every fellow counts 1 / fellows, so that a challenger pays at most beta whatever K."""
    if fellows is not None:
        half = explore(z, spread, favorite, rho, beta / 2, beta_epsilon, targets, follow)
        return half._replace(crowd=half.crowd / max(fellows, 1))
    z, is_favorite = _behavior(z, spread), jnp.arange(len(z)) == favorite
    center = jnp.broadcast_to(z[favorite], z.shape)
    directed = jnp.zeros(len(z), bool)
    if targets is not None:
        targets = jnp.asarray(targets, jnp.float32)
        directed = _known(targets) & ~is_favorite
        center = jnp.where(directed[:, None], targets, center)
    number = lambda x: jnp.asarray(x, jnp.float32)
    return Push(center=center, radius=jnp.where(is_favorite | directed, 0.0, number(rho)),
                crowd=number(~is_favorite), weight=jnp.where(is_favorite, number(beta_epsilon), number(beta)),
                means=z, favorite=jnp.asarray(favorite, jnp.int32), h=number(rho / 2),
                follow=jnp.asarray(follow))


def settle(push, landed, spread, weight=None):
    """Every challenger is tied to the place where exploring has left it (Eq. settlecost), at the favorite's weight,
    or at `weight` if one is given. The favorite keeps its own."""
    is_favorite = jnp.arange(len(push.means)) == push.favorite
    tether = push.weight[push.favorite] if weight is None else jnp.asarray(weight, push.weight.dtype)
    return push._replace(center=jnp.where(is_favorite[:, None], push.center, _behavior(landed, spread)),
                         radius=jnp.zeros_like(push.radius), crowd=jnp.zeros_like(push.crowd),
                         weight=jnp.where(is_favorite, push.weight, tether))


class Memory(typing.NamedTuple):
    """The stream's own memory, and the sum and count per label of all features since the last refresh."""
    stream: typing.Any
    total: jax.Array
    count: jax.Array


class Bonus:
    """Pays minus the spacing term as reward, for fpopp.Trainer."""

    def __init__(self, stream, scale, labels, inform_critic):
        if inform_critic and not isinstance(stream, features.Snapshots):
            raise ValueError("a gait is charged all along, so there is nothing to tell its critic")
        self.stream, self.scale, self.labels = stream, jnp.asarray(scale, jnp.float32), labels
        self.inform_critic = inform_critic

    def start(self, state):
        return Memory(self.stream.start(state.info["g"]), jnp.zeros((self.labels, len(self.scale))),
                      jnp.zeros(self.labels))

    def step(self, memory, state, label, push):
        stream, psi, ready = self.stream.step(memory.stream, state.info["g"], state.done)
        z = psi / self.scale
        ready = ready & _known(z)
        z = jnp.where(ready[:, None], z, 0.0)
        memory = Memory(stream, memory.total.at[label].add(z), memory.count.at[label].add(ready))
        return memory, rewards.kernel_bonus(push.weight[label], charge(z, label, push), ready, self.stream.count)

    def known(self, memory):
        if not self.inform_critic:
            return None
        psi, over = self.stream.so_far(memory.stream)
        z = psi / self.scale
        return jnp.concatenate([jnp.where(jnp.isfinite(z), z, 0.0), over[:, None]], axis=-1)


class LinearMemory(typing.NamedTuple):
    """What each robot's episode was due so far, and how much of it was paid, between minus the allowance and 0."""
    stream: typing.Any
    total: jax.Array
    count: jax.Array
    due: jax.Array
    paid: jax.Array


class LinearBonus(Bonus):
    """The other way to deliver the push (end of Section 5.2), for a control."""

    def start(self, state):
        nothing = jnp.zeros(len(state.done))
        return LinearMemory(*super().start(state), nothing, nothing)

    def step(self, memory, state, label, push):
        tally, _ = super().step(Memory(*memory[:3]), state, label, push)
        everyone, seen = jnp.arange(self.labels), _known(push.means)
        means = jnp.where(seen[:, None], push.means, 0.0)
        added, charged, steps = self.stream.momentary(memory.stream, state.info["g"], means[label] * self.scale)
        P = charge(means, everyone, push)[label] + (slope(means, everyone, push)[label] * added / self.scale).sum(-1)
        due, paid, pay = rewards.linear_bonus(memory.due, memory.paid, P, charged & seen[label] & jnp.isfinite(P),
                                              push.weight[label], steps, self.labels)
        going = state.done == 0
        return LinearMemory(*tally, due * going, paid * going), pay


def refresh(state, push, rate):
    """Folds what each label did in the last iteration into the running means, and starts a new tally. A ring that
    follows the favorite is moved to its new mean."""
    memory = state.memory
    new = memory.total / jnp.maximum(memory.count, 1)[:, None]
    seen = (memory.count > 0) & _known(new)
    mixed = jnp.where(_known(push.means)[:, None], (1 - rate) * push.means + rate * new, new)
    memory = memory._replace(total=jnp.zeros_like(memory.total), count=jnp.zeros_like(memory.count))
    means = jnp.where(seen[:, None], mixed, push.means)
    ring = push.follow & (push.radius > 0) & _known(push.center) & _known(means[push.favorite])
    center = jnp.where(ring[:, None], means[push.favorite], push.center)
    return state._replace(memory=memory), push._replace(means=means, center=center)
