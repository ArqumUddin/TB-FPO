"""The push that keeps labels apart (Section 5.2) and its two phases, explore and settle (Section 5.3).

Behaviors z are always in the units of feature_scales.json here. A row of z that is not
finite stands for a label without a behavior. It is infinitely far from everything, so it
attracts and repels nobody.
"""

import typing

import jax
import jax.numpy as jnp

from src.behavior import features


def kernel(x, h):
    return jnp.exp(-(x**2) / (2 * h**2))


class Push(typing.NamedTuple):
    """Who is sent where, and at what price. Ring, target and tether differ only in these numbers.

    It is an input of the compiled training iteration, so a new round does not compile again.
    """

    center: jax.Array  # (K, d), what each label's place is measured from
    radius: jax.Array  # (K,), how far from it the label is wanted
    crowd: jax.Array  # (K,), 1 if the label also avoids the other challengers, 0 if not
    weight: jax.Array  # (K,), beta
    means: jax.Array  # (K, d), the running means of what each label does
    favorite: jax.Array
    h: jax.Array


def charge(z, label, push):
    """The spacing term P_label(z), between 0 and K - 1. One value per row of z."""
    center, labels = push.center[label], jnp.arange(len(push.means))
    away = 1 - kernel(features.distance(z, center) - push.radius[label], push.h)
    near = kernel(features.distance(z[..., None, :], push.means), push.h)
    fellow = (labels != jnp.asarray(label)[..., None]) & (labels != push.favorite)
    # Nobody can be near a place that is not known, and charging for that would only
    # make long episodes cost more than short ones.
    return jnp.where(_known(center), away, 0.0) + push.crowd[label] * (near * fellow).sum(axis=-1)


def slope(z, label, push):
    """The gradient of `charge` at z, one row per row of z."""
    d, labels = z.shape[-1], jnp.arange(len(push.means))

    def of_kernel(other, radius):
        D = features.distance(z[..., None, :], other)
        # From a place that is not known, or from this very place, no way leads away.
        D = jnp.where((D > 0) & _known(other), D, jnp.inf)
        steep = jnp.where(jnp.isfinite(D), -kernel(D - radius, push.h) * (D - radius) / (push.h**2 * d * D), 0.0)
        return steep[..., None] * jnp.where(_known(other)[..., None], z[..., None, :] - other, 0.0)
    fellow = (labels != jnp.asarray(label)[..., None]) & (labels != push.favorite)
    away = -of_kernel(push.center[label][..., None, :], push.radius[label][..., None])[..., 0, :]
    return away + push.crowd[label][..., None] * (of_kernel(push.means, 0.0) * fellow[..., None]).sum(axis=-2)


def _known(z):
    return jnp.isfinite(z).all(axis=-1)


def _behavior(z, spread):
    """features.behavior gives z = 0 to a policy that has none. Only its spread says so."""
    z = jnp.asarray(z, jnp.float32)
    return jnp.where(jnp.isfinite(jnp.asarray(spread))[:, None], z, jnp.inf)


def explore(z, spread, favorite, rho, beta, beta_epsilon, targets=None):
    """Challengers spread out at distance rho from the favorite, which is tied to its own behavior.

    `z` and `spread` are the last measurement of every label. `targets` has the point that
    each challenger is sent to in a directed search (Eq. dirplacement). A row that is not
    finite, like the scout's, leaves that challenger on the ring (Eq. placement).
    """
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
                means=z, favorite=jnp.asarray(favorite, jnp.int32), h=number(rho / 2))


def settle(push, landed, spread):
    """Every challenger is tied to the place where exploring has left it (Eq. settlecost).

    `landed` and `spread` are measured when exploring ends. The favorite keeps the tether it
    has in `push`, and all others get its weight, which is the lowest one.
    """
    is_favorite = jnp.arange(len(push.means)) == push.favorite
    return push._replace(center=jnp.where(is_favorite[:, None], push.center, _behavior(landed, spread)),
                         radius=jnp.zeros_like(push.radius), crowd=jnp.zeros_like(push.crowd),
                         weight=jnp.full_like(push.weight, push.weight[push.favorite]))


class Memory(typing.NamedTuple):
    stream: typing.Any
    total: jax.Array  # (K, d), the sum of all features seen since the last refresh
    count: jax.Array  # (K,)


class Bonus:
    """Pays minus the spacing term as reward, for fpopp.Trainer. Goes with features.recorded.

    `stream` is features.stream and `scale` what psi is divided by. Each step is paid
    -(beta / N) P(z), N being the number of steps that a whole episode is charged for. The
    bonuses of an episode therefore add up to something between -beta (K - 1) and 0.

    `inform_critic` tells the critic, and never the policy, which snapshots the episode has
    taken so far. The proposal's critic V(s, k) does not know them. At the end of a
    start-to-finish task, the state no longer shows how the robot got there, so such a critic
    cannot foresee the charge, and the choice that caused it is never held to account.
    """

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
        # Physics that breaks gives a feature that is not a number. It is neither charged nor counted.
        ready = ready & _known(z)
        z = jnp.where(ready[:, None], z, 0.0)
        memory = Memory(stream, memory.total.at[label].add(z), memory.count.at[label].add(ready))
        return memory, -jnp.where(ready, push.weight[label] * charge(z, label, push), 0.0) / self.stream.count

    def known(self, memory):
        if not self.inform_critic:
            return None
        psi, over = self.stream.so_far(memory.stream)
        z = psi / self.scale
        return jnp.concatenate([jnp.where(jnp.isfinite(z), z, 0.0), over[:, None]], axis=-1)


class LinearMemory(typing.NamedTuple):
    stream: typing.Any
    total: jax.Array
    count: jax.Array
    due: jax.Array  # per robot, what its episode's rewards add up to so far
    paid: jax.Array  # how much of that it got, which stays between minus the allowance and 0


class LinearBonus(Bonus):
    """The other way to deliver the push (end of Section 5.2), for a control.

    P is replaced by its tangent at the place where the label is now, P(zbar) + slope (z - zbar). That is linear in
    the signals of each step, so a step is paid for what the robot does in it and not for the last W steps. zbar is the
    running mean that `refresh` gives after every iteration, and the direction follows it.

    A tangent has no limits. So the sum over an episode is clipped to those that the kernel has by itself, from
    minus the allowance e = beta (K - 1) to 0, and Proposition 1 holds as before.
    """

    def start(self, state):
        nothing = jnp.zeros(len(state.done))
        return LinearMemory(*super().start(state), nothing, nothing)

    def step(self, memory, state, label, push):
        tally, _ = super().step(Memory(*memory[:3]), state, label, push)  # zbar is found as before
        everyone, seen = jnp.arange(self.labels), _known(push.means)
        means = jnp.where(seen[:, None], push.means, 0.0)
        added, charged, steps = self.stream.momentary(memory.stream, state.info["g"], state.done,
                                                      means[label] * self.scale)
        P = charge(means, everyone, push)[label] + (slope(means, everyone, push)[label] * added / self.scale).sum(-1)
        # Nobody is paid for a label whose place is not known yet, nor for physics that breaks.
        due = memory.due - jnp.where(charged & seen[label] & jnp.isfinite(P), push.weight[label] * P, 0.0) / steps
        allowance = push.weight[label] * (self.labels - 1)
        # If the allowance shrinks in the middle of an episode, as it does when settling begins, what was charged
        # before is not paid back at once. That would be a reward for nothing.
        paid = jnp.clip(due, jnp.minimum(-allowance, memory.paid), 0.0)
        going = state.done == 0
        return LinearMemory(*tally, due * going, paid * going), paid - memory.paid


def refresh(state, push, rate):
    """Folds what each label did in the last iteration into the running means, and starts a new tally.

    A label with nothing to show keeps its old mean. Returns the trainer's state and the push.
    """
    memory = state.memory
    new = memory.total / jnp.maximum(memory.count, 1)[:, None]
    seen = (memory.count > 0) & _known(new)
    mixed = jnp.where(_known(push.means)[:, None], (1 - rate) * push.means + rate * new, new)
    memory = memory._replace(total=jnp.zeros_like(memory.total), count=jnp.zeros_like(memory.count))
    return state._replace(memory=memory), push._replace(means=jnp.where(seen[:, None], mixed, push.means))
