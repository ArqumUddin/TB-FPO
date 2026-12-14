"""RePPO's push in the place of ours, for a control (Section 7.4): a population in which every member is pushed away
from the members that behave most like it. From S. Hedayatian et al., arXiv:2610.36425, Algorithm 1 and Eq. 9 to 13.

A member is a label with separate networks. Its descriptor d holds the episode averages of per-step signals in [-1, 1].
In every iteration it gets a direction p in the space of the signals, of length cap at most, and learns from the
advantage A_task + sum_j p_j A_j, with a critic of its own for the signals. Nothing is added to the reward.
"""

import typing

import jax
import jax.numpy as jnp
import optax
from brax.training.acme import running_statistics
from brax.training.agents.ppo.losses import compute_gae

from src.behavior import features
from src.learners import flow
from src.method.smerl import Episode, begin, follow

# The parts of a gait's feature that are plain averages over time, in its order.
AVERAGES = ("height", "tilt", "speed", "heading", "foot_height", "foot_down", "together", "side")


def averages(g):
    """The signals of one step of every robot whose episode means are entries of the feature of a gait.

    The deviations are left out: how far the torso bobs, and how high each foot lifts within a stride. No signal of a
    single step has them for its mean. That of its square would be nearly the mean height once more.
    """
    now = features.signals(g)
    return jnp.concatenate([now[name].reshape(len(g["height"]), -1) for name in AVERAGES if name in now], axis=-1)


def repulsion(d, F, known, offset, length_squared, neighbors, cap):
    """p, one row per member, from the descriptors d (K, J) and the returns F (K,). Members that nobody has seen yet are
    neither pushed nor do they push."""
    u = jnp.clip((jnp.where(known[:, None], d, 0.0) + 1) / 2, 1e-6, 1 - 1e-6)
    b = jnp.log(u / (1 - u))  # g(d), which spreads out what is close to either limit
    F = jnp.where(known, F, jnp.inf)
    quality = jnp.where(known, F - F.min() + offset, 0.0)
    gap = b[:, None] - b[None]
    apart = (gap**2).sum(axis=-1)
    others = known[:, None] & known[None] & ~jnp.eye(len(d), dtype=bool)
    rank = jnp.argsort(jnp.argsort(jnp.where(others, apart, jnp.inf), axis=1), axis=1)
    strength = 2 * jnp.sqrt(quality[:, None] * quality) / length_squared * jnp.exp(-apart / length_squared)
    c = (jnp.where(others & (rank < neighbors), strength, 0.0)[..., None] * gap).sum(axis=1)
    p = c / (2 * u * (1 - u))  # times the slope of g, which is 2 / (1 - d^2)
    size = jnp.linalg.norm(p, axis=-1, keepdims=True)
    return p * jnp.minimum(1.0, cap / jnp.where(size > 0, size, 1.0))


class Memory(typing.NamedTuple):
    episode: Episode
    total: jax.Array  # (B, J), the sum of every signal over the running episode, and over how many steps
    count: jax.Array
    seen: jax.Array  # (J,), how often each signal was seen since the start, by all robots, its mean and its variance
    mean: jax.Array
    variance: jax.Array
    sums: jax.Array  # (3, J), the same for the running batch: count, sum and sum of squares, measured from `mean`
    ended: jax.Array  # (K, J + 1), descriptors and returns of the episodes that ended in this batch, added up
    episodes: jax.Array  # (K,), how many those are
    average: jax.Array  # (K, J + 1), their moving average, and the sum of the weights that went into it
    weight: jax.Array
    on: jax.Array  # 1, and 0 in the closing stage

    @property
    def deviation(self):
        # A signal that has never changed is at its mean, and any number will do.
        return jnp.where(self.variance > 1e-12, jnp.sqrt(self.variance), 1.0)


class RePPO:
    """A generator for fpopp.Trainer. Goes with features.recorded. `stream` is the one of spacing.Bonus.

    RePPO's signals are chosen by hand and lie in [-1, 1]. Ours are those that our feature is made of. Divided by the
    scale of the feature they would all be at the limit: that is how much whole random episodes differ, and an upright
    walker is 94 of it high. So a signal is measured from its mean over all robots so far and in units of its
    deviation, as the trainer does with observations, and then squashed by tanh.
    """

    def __init__(self, config, stream, decay, offset, length_squared, neighbors, cap):
        if not config.separate:
            raise ValueError("RePPO pushes a population of separate networks")
        self.config, self.stream, self.decay = config, stream, decay
        self.snapshots = isinstance(stream, features.Snapshots)
        self.numbers = dict(offset=offset, length_squared=length_squared, neighbors=neighbors, cap=cap)

    def _signals(self, state, age):
        """Every signal of this step, (B, J), and which of them count."""
        g = state.info["g"]
        if self.snapshots:  # each entry is seen once per episode, at its own instant
            taken = jnp.repeat(age[:, None] == self.stream.instants, g.shape[-1], axis=1)
            return jnp.tile(g, len(self.stream.instants)), taken
        x = averages(g)
        return x, jnp.broadcast_to(age[:, None] > self.stream.settle, x.shape)  # like the feature

    def networks(self, key, state, told):
        """The behavior critics. Each has the size and the input of its policy's critic, and one output per signal."""
        config, signals = self.config, self.start(state).mean.size
        obs = state.obs if config.critic_obs is None else state.obs[config.critic_obs]
        sizes = (obs.shape[-1] + told, *config.critic_hidden, signals)
        return {"behavior_critic": jax.vmap(lambda key: flow.init_mlp(key, sizes))(
            jax.random.split(key, config.labels))}

    def optimizers(self):
        return {"behavior_critic": optax.adam(self.config.learning_rate)}  # like the critic

    def start(self, state):
        x, _ = self._signals(state, jnp.zeros(len(state.done), int))
        (robots, J), K = x.shape, self.config.labels
        return Memory(
            begin(robots), total=jnp.zeros((robots, J)), count=jnp.zeros((robots, J)), seen=jnp.zeros(J),
            mean=jnp.zeros(J), variance=jnp.zeros(J), sums=jnp.zeros((3, J)), ended=jnp.zeros((K, J + 1)),
            episodes=jnp.zeros(K), average=jnp.zeros((K, J + 1)), weight=jnp.zeros(K), on=jnp.ones(()))

    def step(self, memory, state, label):
        x, counts = self._signals(state, memory.episode.age + 1)
        episode, earned, whole = follow(memory.episode, state, self.config.episode_length)
        counts = counts & jnp.isfinite(x)  # physics that breaks is not counted
        away = jnp.where(counts, x - memory.mean, 0.0)
        signal = jnp.tanh(away / memory.deviation)
        total, count = memory.total + signal, memory.count + counts
        # An episode in which a signal was never seen, or whose return is not a number, describes nobody.
        whole = whole & (count > 0).all(axis=-1) & jnp.isfinite(earned)
        row = jnp.concatenate([total / jnp.maximum(count, 1), earned[:, None]], axis=-1)
        going = (state.done == 0)[:, None]
        return memory._replace(
            episode=episode, total=total * going, count=count * going,
            sums=memory.sums + jnp.stack([counts.sum(axis=0), away.sum(axis=0), (away**2).sum(axis=0)]),
            ended=memory.ended.at[label].add(jnp.where(whole[:, None], row, 0.0)),
            episodes=memory.episodes.at[label].add(whole)), {"signal": signal}

    def members(self, memory):
        """Descriptor and return of every member, and who has any."""
        average = memory.average / jnp.where(memory.weight > 0, memory.weight, 1.0)[:, None]
        return average[:, :-1], average[:, -1], memory.weight > 0

    def finish(self, memory, data, params, normalizer):
        """Folds the episodes of a batch into the averages, and gives every step the direction of its label, which then
        holds for all that is learned from this batch."""
        new = memory.episodes > 0
        ended = memory.ended / jnp.maximum(memory.episodes, 1)[:, None]
        # The average starts at 0, and dividing by the weights takes that out again. With the first episodes as the
        # start, one of them would still be four fifths of the average after 20 iterations.
        keep, add = jnp.where(new, self.decay, 1.0), jnp.where(new, 1 - self.decay, 0.0)
        memory = memory._replace(average=keep[:, None] * memory.average + add[:, None] * ended,
                                 weight=keep * memory.weight + add)
        p = memory.on * repulsion(*self.members(memory), **self.numbers)
        return self._measure(memory), {**data, "generated": {**data["generated"], "p": p[data["label"]]}}

    def _measure(self, memory):
        """Mean and deviation of every signal, with the batch that is over. It starts empty tallies for the next one."""
        n, away, squares = memory.sums
        seen = memory.seen + n
        share, some = n / jnp.maximum(seen, 1), jnp.maximum(n, 1)
        away, squares = away / some, squares / some
        # The squares are taken from the old mean, and so the last term moves them to the new one.
        variance = (1 - share) * memory.variance + share * squares - (share * away) ** 2
        return memory._replace(seen=seen, mean=memory.mean + share * away, variance=jnp.maximum(variance, 0.0),
                               sums=jnp.zeros_like(memory.sums), ended=jnp.zeros_like(memory.ended),
                               episodes=jnp.zeros_like(memory.episodes))

    def _values(self, params, normalizer, obs, label, known):
        obs = running_statistics.normalize(obs, normalizer)
        obs = obs if self.config.critic_obs is None else obs[self.config.critic_obs]
        obs = obs if known is None else jnp.concatenate([obs, known], axis=-1)
        # As with the policies, every network runs on the whole batch, and each row keeps the one of its label.
        run = lambda network: flow.mlp(network, self.config.flow.activation, obs)
        return jnp.take_along_axis(jax.vmap(run)(params["behavior_critic"]), label[None, ..., None], axis=0)[0]

    def learn(self, params, normalizer, batch, after, advantage):
        """Mixes the advantages of the signals into that of the task, (B, T), and gives the loss of their critics."""
        signal, p = batch["generated"]["signal"], batch["generated"]["p"]
        truncation, termination = batch["truncation"], batch["termination"]
        if self.snapshots:
            # No instant is left after the time limit, and the last one is on that very step. The critic has the clock.
            truncation, termination = jnp.zeros_like(truncation), termination + truncation
        values = self._values(params, normalizer, batch["obs"], batch["label"], batch["known"])
        following = self._values(params, normalizer, *after)
        gae = jax.vmap(lambda m, v, last: compute_gae(truncation.T, termination.T, m.T, v.T, last,
                                                      self.config.gae_lambda, self.config.discount),
                       in_axes=-1, out_axes=-1)
        targets, along = gae(signal, values, following)
        # One minibatch for all members, as with the advantage of the task.
        along = (along - along.mean(axis=(0, 1))) / (along.std(axis=(0, 1)) + 1e-8)
        error = (targets.swapaxes(0, 1) - values) * (1 - truncation)[..., None]
        return advantage + (p * along.swapaxes(0, 1)).sum(axis=-1), jnp.mean(error**2)

    def forget(self, state, labels):
        """These labels have been recycled. Each is a copy of the favorite now, until its own episodes describe it."""
        average, weight = state.generated.average, state.generated.weight
        for k in labels:
            average, weight = average.at[k].set(0.0), weight.at[k].set(0.0)
        return state._replace(generated=state.generated._replace(average=average, weight=weight))

    def log(self, state):
        """For the log of a round: every member's descriptor and return, and the direction it is pushed in."""
        d, F, known = self.members(state.generated)
        return {"known": known, "d": d, "F": F, "p": repulsion(d, F, known, **self.numbers)}

    def stop(self, state):
        """Nobody is pushed from here on."""
        return state._replace(generated=state.generated._replace(on=jnp.zeros(())))
