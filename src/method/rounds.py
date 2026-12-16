"""A whole run of the method (Algorithm 2 of the proposal): the one place where training and deciding meet."""

import dataclasses
import functools
import json
import os
import pickle
import time
import typing
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.behavior import census, evaluation, features
from src.learners import fpopp
from src.method import direction, gate, schedule, spacing
from src.method.judge import rate, round_fits, vote, winner


CHOICES = {
    "push": (True, False), "weight": ("scheduled", "beta_epsilon", "beta_max"), "settle": (True, False),
    "gate": (True, False), "commitment": ("gradual", "immediate", "last"), "graded": (True, False),
    "radius": ("scheduled", "rho_min", "rho_max"), "scout": (True, False), "direction": ("fitted", "random"),
    "delivery": ("kernel", "linear"), "noise": ("fixed", "scheduled"), "networks": ("shared", "separate"),
    "policy": ("flow", "gaussian"), "recognition": ("none", "smerl"), "repulsion": ("ring", "reppo"),
    "centre": ("measured", "trained"), "holds": ("survived", "ruled"), "crowd": ("sum", "mean"),
    "mixed": ("spread", "excess"), "shown": ("ties", "band"), "pick": ("earning", "different"),
    "label_every_layer": (False, True), "settle_weight": ("epsilon", "scheduled")}


@dataclasses.dataclass(frozen=True)
class Settings:
    """The numbers of one run, named as in the proposal's table of settings. docs/DECISIONS.md explains the switches."""
    K: int
    epsilon: float
    delta: float
    rho_min: float
    rho_max: float
    e_max: float
    I_e: int
    I_s: int
    I_final: int
    N_land: int
    N_eval: int
    M: int
    tries: int
    n0: float
    alpha: float
    w_max: float
    n_reset: int
    Q: int
    c_stop: float
    y_stop: float
    eta_max: float
    L_min: int
    strength: float
    means_rate: float
    recycle_noise: float
    simulation_budget: int

    push: bool = True
    weight: str = "scheduled"
    settle: bool = True
    gate: bool = True
    commitment: str = "gradual"
    graded: bool = True
    radius: str = "scheduled"
    scout: bool = True
    direction: str = "fitted"
    delivery: str = "kernel"
    noise: str = "fixed"
    noise_max: float = 1.0
    networks: str = "shared"
    policy: str = "flow"
    recognition: str = "none"
    repulsion: str = "ring"
    centre: str = "measured"
    holds: str = "survived"
    K_min: int | None = None
    asked_max: int | None = None
    n_open: int = 0
    J_top: float | None = None
    crowd: str = "sum"
    mixed: str = "spread"
    shown: str = "ties"
    tau_share: float = 0.6
    pick: str = "earning"
    label_every_layer: bool = False
    settle_weight: str = "epsilon"

    @property
    def substituted(self):
        """Whether a published push stands in the place of ours."""
        return self.recognition != "none" or self.repulsion != "ring"

    def __post_init__(self):
        for name, choices in CHOICES.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} can be {', '.join(map(str, choices))}, and not {getattr(self, name)}")
        ours = self.push and self.delivery == "kernel" and self.noise == "fixed"
        if self.substituted and not (ours and (self.recognition == "none" or self.repulsion == "ring")):
            raise ValueError("there is one push, and only one thing can stand in its place")
        if self.repulsion == "reppo" and self.networks != "separate":
            raise ValueError("RePPO pushes a population, so its labels need separate networks")
        if self.n_open and self.J_top is None:
            raise ValueError("the search is held open until the favorite earns within e_max of J_top, which is not set")
        if self.K_min is not None and not 2 <= self.K_min <= self.K:
            raise ValueError(f"K_min has to be between 2 and K = {self.K}, not {self.K_min}")
        if self.crowd == "mean" and self.delivery != "kernel":
            raise ValueError("the crowd is averaged only for the kernel delivery, whose allowance it keeps")
        if not 0 <= self.tau_share <= 1:
            raise ValueError(f"tau_share is a share of the best return, between 0 and 1, not {self.tau_share}")


class Standing(typing.NamedTuple):
    """All that one round leaves to the next, apart from the network. `behind` has each label's returns while Behind,
    `alive` which labels are (all, if None), `means` where training last saw each label, `climbed` in how many rounds
    the best favorite so far earned within e_max of J_top, `steps` the simulator steps so far, unless every round
    took `Run.round_steps`, and `rejected` (label, z, round) for every behavior that the judge rejected."""
    z: np.ndarray
    spread: np.ndarray
    behind: tuple
    round: int = 0
    favorite: int = 0
    n: float = 0.0
    ybar: float = 0.0
    J_ref: float = -np.inf
    gaps: tuple = ()
    y: tuple = ()
    returns: tuple = ()
    judged: bool = False
    alive: np.ndarray | None = None
    means: np.ndarray | None = None
    climbed: int = 0
    steps: int | None = None
    rejected: tuple = ()


def first(K, d):
    """Before the first round nobody has been measured."""
    return Standing(np.zeros((K, d)), np.full(K, np.inf), ((),) * K)


class Plan(typing.NamedTuple):
    """What a round runs with: shares w, targets (K, d) that are nan on the ring, the challengers' action noise, the
    labels alive, why those that died now died, and whether x was held at 1."""
    c: float
    x: float
    rho: float
    beta: float
    beta_epsilon: float
    w: np.ndarray
    direction: direction.Direction
    targets: np.ndarray
    noise: float
    alive: np.ndarray
    pruned: dict
    held_open: bool


def living(standing):
    return np.ones(len(standing.z), bool) if standing.alive is None else np.asarray(standing.alive, bool)


def held_open(standing, s):
    """Whether x is held at 1, with nobody asked: until the best favorite has earned within e_max of J_top in n_open
    rounds."""
    return standing.climbed < s.n_open


def openness(standing, s):
    """x of the round that starts from this standing."""
    if held_open(standing, s):
        return 1.0
    return schedule.openness(schedule.confidence(standing.n, s.n0), standing.ybar if s.graded else 1.0)


def places(standing, s):
    """Where the push starts from: where training last saw each label, or what was measured of it."""
    return standing.means if s.centre == "trained" and standing.means is not None else standing.z


PRUNED = ("duplicate", "outside", "return")


def prune(standing, s, x, rho):
    """Which labels live in a round of openness x, and why each of the others died now. Duplicates die first, within
    delta of a living label that earns more, then those outside the trust region rho, then the lowest return, and the
    lowest return first within each. The favorite never dies, and the dead stay dead."""
    alive, favorite = living(standing), standing.favorite
    excess = 0 if s.K_min is None or not standing.returns else alive.sum() - schedule.alive_count(x, s.K_min, s.K)
    if excess <= 0:
        return alive, {}
    J = np.array(standing.returns[-1], float)
    J = np.where(np.isfinite(J), J, -np.inf)
    known, D = np.isfinite(standing.spread), gate.gaps(standing.z, standing.spread, favorite)
    kind, kept = {}, []
    for k in sorted(np.flatnonzero(alive), key=lambda k: (k != favorite, -J[k])):
        if known[k] and any(census.distance(standing.z[k], standing.z[j]) < s.delta for j in kept):
            kind[k] = 0
        else:
            kind[k] = 1 if np.isfinite(D[k]) and D[k] > rho else 2
            kept += [k] if known[k] else []
    dying = sorted((k for k in kind if k != favorite), key=lambda k: (kind[k], J[k], k))[:excess]
    alive = alive.copy()
    alive[dying] = False
    return alive, {int(k): PRUNED[kind[k]] for k in dying}


def plan(standing, s, seed):
    """Lines 1 to 3 of Algorithm 2: what the next round runs with. It draws from the seed and the round alone."""
    favorite, (K, d) = standing.favorite, standing.z.shape
    c = schedule.confidence(standing.n, s.n0)
    opened, x = held_open(standing, s), openness(standing, s)
    rho = schedule.radius({"scheduled": x, "rho_min": 0.0, "rho_max": 1.0}[s.radius], s.rho_min, s.rho_max)
    alive, pruned = prune(standing, s, x, rho)
    A = int(alive.sum())
    beta = schedule.weight({"scheduled": x, "beta_epsilon": 0.0, "beta_max": 1.0}[s.weight], s.epsilon, s.e_max, A,
                           s.crowd)
    beta_epsilon = schedule.floor_weight(s.epsilon, A, s.crowd)
    noise = 1.0
    if s.noise == "scheduled":
        noise, beta = 1.0 + (s.noise_max - 1.0) * x, 0.0
    if not s.push or s.substituted:
        beta = beta_epsilon = 0.0
    committed = {"gradual": c, "immediate": 1.0 if standing.y else c, "last": 0.0}[s.commitment]
    w = schedule.shares(committed, K, s.w_max, favorite, alive)

    fixed = None
    if s.direction == "random":
        fixed = direction.random_units(1, d, np.random.default_rng([seed, 0, 1]))[0]
    gaps = np.reshape(standing.gaps, (-1, d)) / s.rho_max
    found = direction.estimate(gaps, standing.y, s.strength, s.eta_max, s.L_min, fixed)
    targets = np.full((K, d), np.nan)
    if np.isfinite(standing.spread[favorite]):
        rng = np.random.default_rng([seed, standing.round])
        centre = places(standing, s)[favorite]
        for k, t in direction.targets(centre, found, rho, favorite, K, rng, s.scout, np.flatnonzero(alive)).items():
            targets[k] = t
    return Plan(c, x, rho, beta, beta_epsilon, w, found, targets, noise, alive, pruned, opened)


def vendi(z, h):
    """The Vendi score: how many different behaviors there are among the rows of z, as a smooth count."""
    if not len(z):
        return 0.0
    D = census.distance(z[:, None], z[None])
    p = np.linalg.eigvalsh(np.exp(-D**2 / (2 * h**2)) / len(z))
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def _stalled(returns, s):
    """Whether the last n_reset rounds were all Behind and gained no more than epsilon."""
    return len(returns) >= s.n_reset and not returns[-1] - returns[-s.n_reset] > s.epsilon


def _converged(returns, s):
    """Whether every label has once gone n_reset rounds without gaining more than epsilon."""
    own = [[row[k] for row in returns] for k in range(s.K)]
    return all(any(_stalled(J[:i], s) for i in range(len(J) + 1)) for J in own)


def askable(standing, s):
    """How many behaviors one more round can ask the judge about: one per living challenger, and asked_max at most."""
    challengers = int(living(standing).sum()) - 1
    return challengers if s.asked_max is None else min(challengers, s.asked_max)


def worst_round(standing, s):
    """The most calls that one more round can make, every question sent all its tries."""
    return s.tries * (s.M * askable(standing, s) + 1)


def _farthest(z, spread, favorite):
    """The realized radius: how far from the favorite a label was measured. None around one without a behavior."""
    D = gate.gaps(z, spread, favorite)
    return float(D[np.isfinite(D)].max()) if np.isfinite(spread[favorite]) else None


def _held(J, z, steady, J_ref, s):
    """For the log: the labels of one behavior each that earn as much as the best, and how many behaviors those are."""
    held = [k for k in range(s.K) if J[k] >= J_ref - s.epsilon and steady[k]]
    return {"held": held, "behaviors": len(set(census.group(z[held], np.nextafter(s.delta, 0)))),
            "vendi": vendi(z[held], s.delta / 2)}


def _band(J, alive, x, s):
    """J_best, the best return of a living label, tau(x) and the floor J_best - tau below which a label is Behind
    (`Settings.shown`). Without the gate nobody is Behind, and without a living return everybody is."""
    known = alive & np.isfinite(J)
    if not known.any():
        return -np.inf, np.inf, np.inf
    J_best = float(np.max(np.asarray(J, float)[known]))
    tau = schedule.band(x, s.epsilon, s.tau_share * abs(J_best)) if s.gate else np.inf
    return J_best, tau, J_best - tau


def decide(standing, J, z, spread, clip, judge, s, final=False):
    """Lines 6 to 20 of Algorithm 2, from the measurements of a round to what it leaves to the next, and to the log.
    The dead labels of `standing.alive` are measured as nothing and never recycled."""
    old, clip, calls, alive = standing.favorite, functools.cache(clip), judge.calls, living(standing)
    band = s.epsilon if s.gate else np.inf
    J_ref = gate.stand_in(standing.J_ref, J[old])
    D = gate.gaps(z, spread, old)
    floor, banded, picked = None, {}, {}
    if s.shown == "band":
        J_best, tau, floor = _band(J, alive, openness(standing, s), s)
        banded = {"J_best": J_best, "tau": tau}
    bins = gate.bins(J, D, spread, old, J_ref, band, s.delta, s.mixed, floor)
    clusters = gate.clusters(bins, J, z, s.delta)
    if s.pick == "different":
        clusters, unchanged = gate.fresh(clusters, D, z, standing.rejected, s.delta)
        picked["unchanged"] = unchanged

    installed = None if banded else gate.installed_by_return(bins, J, old, J_ref, band)
    by, votes = "return", {}
    returns = (*standing.returns, tuple(map(float, J)))
    asks = s.commitment != "last" or final or (installed is None and _converged(returns, s))
    asks = asks and not held_open(standing, s)
    if installed is None:
        votes = {rivals[0]: vote(judge, clip(rivals[0]), clip(old), s.M) if asks else None
                 for rivals in clusters[: s.asked_max]}
        installed, by = winner(votes, J, s.M), "judge"
    verdicts = {j: v for j, v in votes.items() if v is not None}

    favorite, n, new_J_ref = old, standing.n, J_ref
    if installed is not None:
        gate.check_switch(J[installed], *((J_best, tau) if banded else (J_ref, band)))
        favorite, n = installed, schedule.switch(n, D[installed], s.rho_max)
        new_J_ref = gate.stand_in(J_ref, J[installed])
    elif verdicts or (not votes and s.holds == "survived"):
        n = schedule.hold(n)
    y = rate(judge, clip(favorite)) if asks else None
    alpha = 1.0 if s.commitment == "last" else s.alpha
    ybar = standing.ybar if y is None else schedule.smooth(standing.ybar, y, alpha)

    behind = [(*earlier, float(J[k])) if bins[k] == "behind" and alive[k] else ()
              for k, earlier in enumerate(standing.behind)]
    recycled = [k for k in range(s.K) if _stalled(behind[k], s)]
    new_spread = np.array(spread, float)
    for k in recycled:
        behind[k], new_spread[k] = (), np.inf

    rejected = [(int(j), tuple(map(float, z[j])), standing.round) for j, v in verdicts.items() if v <= s.M / 2]
    if s.pick == "different":
        picked["rejected"] = [{"label": k, "z": list(place), "round": r} for k, place, r in rejected]
    climbed = standing.climbed + int(s.n_open > 0 and new_J_ref >= s.J_top - s.e_max)
    after = Standing(
        z, new_spread, tuple(behind), standing.round + 1, favorite, n, ybar, new_J_ref,
        standing.gaps + tuple(direction.separation(z, spread, j, old) for j in verdicts),
        standing.y + tuple(v / s.M for v in verdicts.values()), returns,
        s.commitment == "last" and asks, standing.alive, standing.means, climbed,
        rejected=standing.rejected + (tuple(rejected) if s.pick == "different" else ()))
    shown = {favorite, *votes} | ({old} if votes else set())
    liked = clip(favorite).utility
    return after, {
        "J_ref": J_ref, "D": D, "bins": bins, "clusters": clusters, "votes": votes, "installed": installed,
        "by": None if installed is None else by, "n": n, "y": y, "ybar": ybar, "new_J_ref": new_J_ref,
        "recycled": recycled, "utility": {k: clip(k).utility for k in sorted(shown)},
        "verdicts": [{"rival": j, "favorite": old, "votes": v, "D": D[j],
                      "utility_of_rival": clip(j).utility, "utility_of_favorite": clip(old).utility}
                     for j, v in verdicts.items()],
        "favorite_is_wanted": None if np.isnan(liked) else bool(liked >= s.y_stop),
        "realized_radius": _farthest(z, spread, old),
        **_held(J, z, gate.consistent(D, spread, old, s.delta, s.mixed), new_J_ref, s),
        "calls": judge.calls - calls, "climbed": climbed, **banded, **picked}


def recycle(state, labels, favorite, noise, key, separate=False):
    """Overwrites the two embeddings of some labels by the favorite's plus small noise."""
    params = dict(state.params)
    networks = [part for part in ("policy", "critic", "behavior_critic") if separate and part in params]
    for k in labels:
        for part in networks:
            params[part] = jax.tree.map(lambda x: x.at[k].set(x[favorite]), params[part])
        for table, key_table in zip(("policy_label", "critic_label"), jax.random.split(key)):
            rows = params[table]
            draw = jax.random.normal(jax.random.fold_in(key_table, k), rows[k].shape)
            params[table] = rows.at[k].set(rows[favorite] + noise * draw)
    return state._replace(params=params)


class Measured(typing.NamedTuple):
    """One row per label that was run: return and its standard error, z, spread, the episodes, and how much each limps
    if that is measured."""
    J: np.ndarray
    J_error: np.ndarray
    z: np.ndarray
    spread: np.ndarray
    episodes: list
    limp: np.ndarray | None = None


def evaluator(task, env, config, scale, settle=0, record=lambda data: (), together=1, limp=None):
    """Compiles how a label is measured: new episodes, zero-sampled and without any bonus. `together` labels are
    measured in one call, from the same starts as one at a time. `limp(g, alive)`, if given, is measured on the same
    episodes."""
    signals, summarize = task
    g_of = signals(env)

    def measure(params, normalizer, label, key, episodes):
        act = fpopp.policy(params, normalizer, config, env, label=label)
        reward, alive, (g, kept) = evaluation.rollout(env, act, key, episodes, config.episode_length,
                                                      record=lambda data: (g_of(data), record(data)))
        psi = features.per_episode(summarize, g, alive, settle)
        found = (reward * alive).sum(axis=0), features.behavior(psi / scale), alive, kept
        return found if limp is None else (*found, limp(g, alive))

    one = jax.jit(measure, static_argnums=4)
    several = jax.jit(lambda params, normalizer, labels, key, episodes: jax.vmap(
        lambda label: measure(params, normalizer, label, key, episodes))(labels), static_argnums=4)

    def rows(state, key, episodes, labels):
        if together == 1:
            return [jax.device_get(one(state.params, state.normalizer, k, key, episodes)) for k in labels]
        labels, found = list(labels), []
        for first_label in range(0, len(labels), together):
            chunk = labels[first_label : first_label + together]
            padded = jnp.asarray(chunk + chunk[-1:] * (together - len(chunk)))
            out = jax.device_get(several(state.params, state.normalizer, padded, key, episodes))
            found += [jax.tree.map(lambda x: x[i], out) for i in range(len(chunk))]
        return found

    def evaluate(state, key, episodes, labels):
        found = rows(state, key, episodes, labels)
        returns, behaviors, alive, kept = zip(*[row[:4] for row in found])
        z, spread = zip(*behaviors)
        J = np.array(returns, float)
        return Measured(J.mean(axis=1), J.std(axis=1, ddof=1) / episodes**0.5, np.array(z, float),
                        np.array(spread, float), list(zip(returns, alive, kept)),
                        None if limp is None else np.array([row[4] for row in found], float))
    return evaluate


def write(path, data):
    """Replaces a file in one step, so that a killed run leaves the old one or the new one."""
    part = path.with_suffix(".part")
    with open(part, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(part, path)


def save(path, content):
    write(path, pickle.dumps(content))


def load(path):
    return pickle.loads(path.read_bytes())


def _line(entry):
    return json.dumps(entry, default=lambda x: x.tolist())


class Run:
    """One run in its own folder. `run` trains until it is done, also from where a killed run stood."""

    def __init__(self, trainer, evaluate, clip, judge, settings, seed, folder, wanted=None):
        s, config = settings, trainer.config
        if judge.tries > s.tries:
            raise ValueError(f"the judge may send a question {judge.tries} times, and Q allows for {s.tries}")
        self.trainer, self.evaluate, self.clip, self.judge = trainer, evaluate, clip, judge
        self.settings, self.seed, self.wanted = settings, seed, wanted
        self.key = fpopp.evaluation_key(seed)
        self.train_steps = (s.I_e + s.I_s) * config.steps_per_iteration
        self.label_steps = (s.N_land + s.N_eval) * config.episode_length
        self.round_steps = self.train_steps + s.K * self.label_steps
        self.closing_steps, self.last_steps = s.I_final * config.steps_per_iteration, s.N_eval * config.episode_length
        self.folder = Path(folder)
        self.log, self.checkpoint = self.folder / "rounds.jsonl", self.folder / "checkpoint.pkl"
        written, numbers = self.folder / "settings.json", {"seed": seed, **dataclasses.asdict(s)}
        if self.checkpoint.exists():
            changed = [name for name, value in json.loads(written.read_text()).items() if numbers[name] != value]
            if changed:
                raise ValueError(f"{self.folder} holds a run with another {', '.join(changed)}")
            saved = load(self.checkpoint)
            like = jax.eval_shape(lambda: trainer.start(seed))
            self.state = jax.tree.unflatten(jax.tree.structure(like), saved["state"])
            self.standing = Standing(**saved["standing"])
            judge.restore(saved["judge"])
        else:
            written.write_text(json.dumps(numbers, indent=1))
            self.state = trainer.start(seed)
            self.standing = first(s.K, len(trainer.bonus.scale))
        if self.log.exists():
            lines = self.log.read_bytes().splitlines(keepends=True)
            os.truncate(self.log, sum(map(len, lines[: self.standing.round])))

    def spent(self):
        """The simulator steps of the rounds so far."""
        standing = self.standing
        return standing.round * self.round_steps if standing.steps is None else standing.steps

    def round_cost(self, alive=None):
        """The simulator steps of a round in which these labels, or those alive now, are measured."""
        return self.train_steps + int((living(self.standing) if alive is None else alive).sum()) * self.label_steps

    def _affords(self, rounds, alive=None):
        """Whether so many more rounds, each as dear as the next, and all that comes after them stay within the
        simulation budget."""
        return (self.spent() + rounds * self.round_cost(alive) + self.closing_steps + self.last_steps
                <= self.settings.simulation_budget)

    def end(self):
        """Why no other round starts, or None."""
        s, standing = self.settings, self.standing
        if standing.judged:
            return schedule.Stop("judged" if self._affords(1) else "simulation budget",
                                 standing.ybar >= s.y_stop)
        return schedule.stop(schedule.confidence(standing.n, s.n0), standing.ybar, s.c_stop, s.y_stop,
                             round_fits(self.judge.calls, askable(standing, s) + 1, s.M, s.Q, s.tries),
                             self._affords(1))

    def _train(self, iterations, push, w, noise=1.0):
        """Calls Algorithm 1 so many times. `noise` is that of the challengers."""
        multiples = None
        if self.settings.noise == "scheduled":
            multiples = np.where(np.arange(self.settings.K) == push.favorite, 1.0, noise)
        for _ in range(iterations):
            state = self.trainer.iterate(self.state, w, push, multiples)
            self.state, push = spacing.refresh(state, push, self.settings.means_rate)
        return push

    def round(self):
        """One round of Algorithm 2, from the plan to the checkpoint. Returns its log entry."""
        began, s, planned = time.perf_counter(), self.settings, plan(self.standing, self.settings, self.seed)
        before, trained = self.standing._replace(alive=planned.alive), s.centre == "trained"
        steps = self.spent() + self.round_cost(planned.alive)
        key_land, key_eval, key_recycle = jax.random.split(jax.random.fold_in(self.key, before.round), 3)

        push = spacing.explore(places(before, s), np.where(planned.alive, before.spread, np.inf), before.favorite,
                               planned.rho, planned.beta, planned.beta_epsilon, planned.targets, trained,
                               None if s.crowd == "sum" else int(planned.alive.sum()) - 2)
        push = self._train(s.I_e, push, planned.w, planned.noise)
        landed, left = self._measure(key_land, s.N_land, planned.alive), np.asarray(push.means)
        if s.settle:
            tether = planned.beta if s.settle_weight == "scheduled" else None
            push = self._train(s.I_s, spacing.settle(push, left if trained else landed.z, landed.spread, tether),
                               planned.w)
        else:
            push = self._train(s.I_s, push, planned.w, planned.noise)
        measured = self._measure(key_eval, s.N_eval, planned.alive)
        self.standing, decided = decide(before, measured.J, measured.z, measured.spread,
                                        lambda k: self.clip(self.state, k, measured), self.judge, s,
                                        final=not self._affords(2, planned.alive))
        self.standing = self.standing._replace(means=np.asarray(push.means), steps=steps)
        self._keep_policy(f"policy_{before.round:03}.pkl", ("policy", "policy_label"))
        self.state = recycle(self.state, decided["recycled"], self.standing.favorite, s.recycle_noise, key_recycle,
                             self.trainer.config.separate)
        generator, generated = self.trainer.generator, {}
        if generator:
            generated["generator"] = jax.device_get(generator.log(self.state))
            self.state = generator.forget(self.state, decided["recycled"])

        end = self.end()
        wanted = self.wanted if np.isfinite(before.spread[before.favorite]) else None
        entry = {
            "round": before.round, "favorite": before.favorite, "c": planned.c, "x": planned.x, "rho": planned.rho,
            "beta": planned.beta, "beta_epsilon": planned.beta_epsilon, "noise": planned.noise, "w": planned.w,
            "g": planned.direction.g, "accuracy": planned.direction.accuracy, "eta": planned.direction.eta,
            "cosine": direction.cosine(planned.direction.g, before.z[before.favorite], wanted),
            "targets": {k: t for k, t in enumerate(planned.targets) if np.isfinite(t).all()},
            "landed": {"J": landed.J, "z": landed.z, "spread": landed.spread,
                       "realized_radius": _farthest(landed.z, landed.spread, before.favorite),
                       **({"trained_radius": _farthest(left, landed.spread, before.favorite)} if trained else {})},
            "alive": planned.alive, "pruned": planned.pruned, "held_open": planned.held_open,
            "J": measured.J, "J_error": measured.J_error, "z": measured.z, "spread": measured.spread,
            **({} if measured.limp is None else {"limp": measured.limp}),
            **decided, **generated, "total_calls": self.judge.calls, "stop": end and end.reason,
            "steps": steps, "seconds": time.perf_counter() - began}
        self._keep_round(entry)
        return entry

    def _measure(self, key, episodes, alive):
        """Measures the labels that are alive. The others have no return and no behavior."""
        if alive.all():
            return self.evaluate(self.state, key, episodes, range(len(alive)))
        labels = [int(k) for k in np.flatnonzero(alive)]
        found = self.evaluate(self.state, key, episodes, labels)
        J, J_error, spread, limp = (np.full(len(alive), value) for value in (np.nan, np.nan, np.inf, np.nan))
        z, kept = np.zeros((len(alive), found.z.shape[1])), [None] * len(alive)
        J[labels], J_error[labels], z[labels], spread[labels] = found.J, found.J_error, found.z, found.spread
        for k, episodes_of_k in zip(labels, found.episodes):
            kept[k] = episodes_of_k
        if found.limp is not None:
            limp[labels] = found.limp
        return Measured(J, J_error, z, spread, kept, None if found.limp is None else limp)

    def _keep_round(self, entry):
        """Writes the line of a round and then its checkpoint, so that a round that was lost is done again."""
        with open(self.log, "a") as file:
            file.write(_line(entry) + "\n")
            file.flush()
            os.fsync(file.fileno())
        save(self.checkpoint, {"standing": self.standing._asdict(), "judge": self.judge.state(),
                               "state": jax.tree.leaves(jax.device_get(self.state))})

    def _keep_policy(self, name, parts):
        """Writes what fpopp.policy needs, with the favorite's label."""
        save(self.folder / name, {"params": jax.device_get({part: self.state.params[part] for part in parts}),
                                  "normalizer": jax.device_get(self.state.normalizer),
                                  "label": self.standing.favorite})

    def _close(self):
        """The closing stage (Section 5.9): every robot follows the favorite, and nothing is added to the reward."""
        s, standing = self.settings, self.standing
        self.state = self.state._replace(label=jnp.full_like(self.state.label, standing.favorite))
        if self.trainer.generator:
            self.state = self.trainer.generator.stop(self.state)
        free = spacing.explore(standing.z, standing.spread, standing.favorite, s.rho_min, beta=0.0, beta_epsilon=0.0)
        self._train(s.I_final, free, np.eye(s.K)[standing.favorite])

    def run(self):
        """Returns what is in result.json. Its presence marks a finished run."""
        path = self.folder / "result.json"
        if path.exists():
            return json.loads(path.read_text())
        while (end := self.end()) is None:
            self.round()
        standing, steps = self.standing, self.spent() + self.last_steps
        if end.acceptable:
            self._close()
            steps += self.closing_steps
        last = self.evaluate(self.state, jax.random.fold_in(self.key, standing.round), self.settings.N_eval,
                             [standing.favorite])
        result = {"stop": end.reason, "acceptable": end.acceptable, "rounds": standing.round,
                  "favorite": standing.favorite, "n": standing.n, "ybar": standing.ybar, "J_ref": standing.J_ref,
                  "J": last.J[0], "J_error": last.J_error[0], "z": last.z[0], "spread": last.spread[0],
                  "slipped": bool(not last.J[0] >= standing.J_ref - self.settings.epsilon),
                  "calls": self.judge.calls, "steps": steps}
        self._keep_policy("policy.pkl", tuple(self.state.params))
        write(path, _line(result).encode())
        return json.loads(path.read_text())
