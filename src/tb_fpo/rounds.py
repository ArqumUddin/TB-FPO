"""A whole run of the method (Algorithm 2 of the proposal): the one place where training and deciding meet.

A round explores, locates the challengers, settles, measures every label and decides. `plan` and
`decide` are the rules. They work on measured numbers alone. `Run` does the training between them,
and writes down every round so that a run that was killed goes on as if nothing had happened.

Labels are numbered from 0, and behaviors z are in the units of feature_scales.json. A label whose
spread is infinite has no known behavior, and its z means nothing.
"""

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

from tb_fpo import (census, configs, direction, evaluation, features, fpopp, gate, gaussian, measure, references,
                    reppo, schedule, smerl, spacing, strips, tasks)
from tb_fpo.judge import Clip, SimulatedJudge, rate, round_fits, utility, vote, winner


# What the controls of Section 7.4 can choose in Settings. The first choice is the method itself.
CHOICES = {
    "push": (True, False), "weight": ("scheduled", "beta_epsilon", "beta_max"), "settle": (True, False),
    "gate": (True, False), "commitment": ("gradual", "immediate", "last"), "graded": (True, False),
    "radius": ("scheduled", "rho_min", "rho_max"), "scout": (True, False), "direction": ("fitted", "random"),
    "delivery": ("kernel", "linear"), "noise": ("fixed", "scheduled"), "networks": ("shared", "separate"),
    "policy": ("flow", "gaussian"), "recognition": ("none", "smerl"), "repulsion": ("ring", "reppo")}


@dataclasses.dataclass(frozen=True)
class Settings:
    """The numbers of one run, named as in the proposal's table of settings. configs/rounds.yaml explains them."""
    K: int
    epsilon: float  # in units of return
    delta: float
    rho_min: float
    rho_max: float
    e_max: float  # in units of return
    I_e: int
    I_s: int
    I_final: int
    N_land: int  # episodes per label to locate it between the two phases
    N_eval: int
    M: int
    tries: int  # how often one question to the judge may be sent, for the worst case of a round
    n0: float
    alpha: float
    w_max: float
    n_reset: int
    Q: int
    c_stop: float
    y_stop: float
    eta_max: float
    L_min: int
    strength: float  # of the regularization of the direction model
    means_rate: float  # weight of the newest iteration in the running means
    recycle_noise: float
    simulation_budget: int  # simulator steps, with all evaluations and the closing stage

    # One component each, for the controls. configs/rounds.yaml says what every choice does.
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
    noise_max: float = 1.0  # what noise: scheduled goes up to, and nothing else looks at
    networks: str = "shared"
    policy: str = "flow"
    recognition: str = "none"
    repulsion: str = "ring"

    @property
    def substituted(self):
        """Whether a published push stands in the place of ours."""
        return self.recognition != "none" or self.repulsion != "ring"

    def __post_init__(self):
        for name, choices in CHOICES.items():
            # A misspelled one would otherwise run the method under the name of the control.
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} can be {', '.join(map(str, choices))}, and not {getattr(self, name)}")
        ours = self.push and self.delivery == "kernel" and self.noise == "fixed"
        if self.substituted and not (ours and (self.recognition == "none" or self.repulsion == "ring")):
            raise ValueError("there is one push, and only one thing can stand in its place")
        if self.repulsion == "reppo" and self.networks != "separate":
            raise ValueError("RePPO pushes a population, so its labels need separate networks")


class Standing(typing.NamedTuple):
    """All that one round leaves to the next, apart from the network."""
    z: np.ndarray  # (K, d), every label as it was last measured
    spread: np.ndarray  # (K,)
    behind: tuple  # per label, its returns in the rounds that it has been Behind without a break
    round: int = 0
    favorite: int = 0  # the proposal does not say who is first. Without a return on record, any label ahead replaces it
    n: float = 0.0
    ybar: float = 0.0
    J_ref: float = -np.inf
    gaps: tuple = ()  # one Delta per verdict so far, and the rival's share of the votes
    y: tuple = ()
    # For the control that chooses last: the returns of all labels, one row per round, and whether it has chosen.
    returns: tuple = ()
    judged: bool = False


def first(K, d):
    """Before the first round nobody has been measured."""
    return Standing(np.zeros((K, d)), np.full(K, np.inf), ((),) * K)


class Plan(typing.NamedTuple):
    c: float
    x: float
    rho: float
    beta: float
    beta_epsilon: float
    w: np.ndarray  # the shares
    direction: direction.Direction
    targets: np.ndarray  # (K, d), not a number for labels that stay on the ring
    noise: float  # what the action noise of the challengers is multiplied by while they explore


def fixed_direction(s, seed, d):
    """The control "random direction": one unit vector that a run keeps for all its rounds. None for any other."""
    # The third number keeps it apart from everything that the rounds of this seed draw.
    return direction.random_units(1, d, np.random.default_rng([seed, 0, 1]))[0] if s.direction == "random" else None


def plan(standing, s, rng, fixed=None):
    """Lines 1 to 3 of Algorithm 2: what the next round runs with. `fixed` is what `fixed_direction` gives."""
    c = schedule.confidence(standing.n, s.n0)
    # Ungraded, every favorite passes for a perfect one. Only here, as stopping still asks for a good grade.
    x = schedule.openness(c, standing.ybar if s.graded else 1.0)
    # A radius or a weight that is held at one of its ends is what an openness of 0 or 1 would give.
    rho = schedule.radius({"rho_min": 0.0, "rho_max": 1.0}.get(s.radius, x), s.rho_min, s.rho_max)
    K, d = standing.z.shape
    beta = schedule.weight({"beta_epsilon": 0.0, "beta_max": 1.0}.get(s.weight, x), s.epsilon, s.e_max, K)
    beta_epsilon = schedule.floor_weight(s.epsilon, K)
    noise = 1.0
    if s.noise == "scheduled":
        # "Confidence scales action noise in place of a feature-space radius." Without a radius there is no ring, no
        # target and no width for the challengers to keep apart by, so nothing of the push is left while they explore.
        # The tethers hold a label in its place and do not search, so they stay, with the width they always have.
        noise, beta = schedule.radius(x, 1.0, s.noise_max), 0.0
    if not s.push or s.substituted:
        # "Every bonus removed", so the tethers go too. They also go where another method's push does the work of ours,
        # in both phases of a round: neither SMERL nor RePPO has a favorite, a radius or a phase without a push. The
        # rounds keep their length and their measurements.
        beta = beta_epsilon = 0.0
    # What the shares take for the confidence. The first verdict has a winner also if the favorite held, and
    # after a later switch it is the new favorite that gets the most. The confidence itself stays what it is, as
    # the radius and the end of the run hang on it.
    earned = {"gradual": c, "immediate": 1.0 if standing.y else c, "last": 0.0}[s.commitment]
    # Distances of 1 on the arm and of 20 on the quadruped would need a regularization of their
    # own. As shares of rho_max they do not, and dividing by one number leaves the direction as it is.
    gaps = np.reshape(standing.gaps, (-1, d)) / s.rho_max
    found = direction.estimate(gaps, standing.y, s.strength, s.eta_max, s.L_min, fixed)
    targets = np.full((K, d), np.nan)
    if np.isfinite(standing.spread[standing.favorite]):  # or there is nothing to measure a target from
        sent = direction.targets(standing.z[standing.favorite], found, rho, standing.favorite, K, rng, s.scout)
        for k, t in sent.items():
            targets[k] = t
    return Plan(c, x, rho, beta, beta_epsilon, schedule.shares(earned, K, s.w_max, standing.favorite), found, targets,
                noise)


def vendi(z, h):
    """The Vendi score: how many different behaviors there are among the rows of z, as a smooth count."""
    if not len(z):
        return 0.0
    D = census.distance(z[:, None], z[None])
    p = np.linalg.eigvalsh(np.exp(-D**2 / (2 * h**2)) / len(z))
    p = p[p > 0]  # rounding can take a zero just below itself
    return float(np.exp(-(p * np.log(p)).sum()))


def _stalled(returns, s):
    """Whether the last n_reset rounds were all Behind and gained no more than epsilon."""
    # Asked this way round, a return that is not a number is no gain either.
    return len(returns) >= s.n_reset and not returns[-1] - returns[-s.n_reset] > s.epsilon


def _converged(returns, s):
    """Whether every label has once gone n_reset rounds without gaining more than epsilon.

    The proposal does not say when a label has converged. This is the rule by which it calls a challenger stalled, so
    it adds no number. Once is enough, because a stalled challenger is recycled and learns anew. Two of them could
    take turns at it, and would never be done at the same time.
    """
    own = [[row[k] for row in returns] for k in range(s.K)]
    return all(any(_stalled(J[:i], s) for i in range(len(J) + 1)) for J in own)


def _farthest(z, spread, favorite):
    """The realized radius: how far from the favorite a label was measured. None around one without a behavior."""
    D = gate.gaps(z, spread, favorite)
    return float(D[np.isfinite(D)].max()) if np.isfinite(spread[favorite]) else None


def decide(standing, J, z, spread, clip, judge, s, final=False):
    """Lines 6 to 20 of Algorithm 2, from the measurements of a round to what it leaves to the next.

    `clip(k)` gives what the judge is shown of label k. It is asked for only when needed, as
    rendering costs time. `final` says that no other round fits the simulation budget, which only
    the control that chooses last looks at. Returns the new standing and what is to be logged.
    """
    favorite, clip, calls = standing.favorite, functools.cache(clip), judge.calls
    # Without the gate every return is inside the band, so nobody is Ahead or Behind and no favorite slips. What
    # remains is that a rival needs a single behavior, and one that the favorite does not have. Proposition 2 then
    # promises nothing, which is what this control is there to show.
    band = s.epsilon if s.gate else np.inf
    J_ref = gate.stand_in(standing.J_ref, J[favorite])
    D = gate.gaps(z, spread, favorite)
    bins = gate.bins(J, z, spread, favorite, J_ref, band, s.delta)
    clusters, votes = gate.clusters(bins, J, z, s.delta), {}
    installed = gate.installed_by_return(bins, J, favorite, J_ref, band)
    by = None if installed is None else "return"
    returns = (*standing.returns, tuple(map(float, J)))
    # Who chooses last puts the judge off until every label has converged and return has no more to say.
    asks = s.commitment != "last" or final or (installed is None and _converged(returns, s))
    if installed is None:
        # A pairing that was put off has no verdict, like one whose answers cannot be read.
        votes = {group[0]: vote(judge, clip(group[0]), clip(favorite), s.M) if asks else None for group in clusters}
        installed = winner(votes, J, s.M)
        by = None if installed is None else "judge"
    verdicts = {j: v for j, v in votes.items() if v is not None}

    n, new_ref = standing.n, J_ref
    if installed is not None:
        gate.check_switch(J[installed], J_ref, band)
        n, new_ref = schedule.switch(n, D[installed], s.rho_max), gate.stand_in(J_ref, J[installed])
        favorite = installed
    elif verdicts or not votes:  # with rivals but without a single verdict, the favorite was not tested
        n = schedule.hold(n)
    y = rate(judge, clip(favorite)) if asks else None
    # Whoever chooses last has one grade, which is its own mean. Smoothed from 0, no favorite could be acceptable.
    alpha = 1.0 if s.commitment == "last" else s.alpha
    ybar = standing.ybar if y is None else schedule.smooth(standing.ybar, y, alpha)

    behind = [(*old, float(J[k])) if bins[k] == "behind" else () for k, old in enumerate(standing.behind)]
    recycled = [k for k, returns in enumerate(behind) if _stalled(returns, s)]
    known = np.array(spread, float)
    # What was measured is not what these labels will do from now on.
    known[recycled] = np.inf
    behind = tuple(() if k in recycled else returns for k, returns in enumerate(behind))

    shown = {*votes, favorite} | ({standing.favorite} if votes else set())
    # By the method's band also without the gate, or the counts could not be compared.
    held = [k for k in range(s.K) if J[k] >= new_ref - s.epsilon and spread[k] <= s.delta / 2]
    liked = clip(favorite).utility
    after = Standing(
        z, known, behind, standing.round + 1, favorite, n, ybar, new_ref,
        standing.gaps + tuple(direction.separation(z, spread, j, standing.favorite) for j in verdicts),
        standing.y + tuple(v / s.M for v in verdicts.values()), returns,
        s.commitment == "last" and asks)
    return after, {
        "J_ref": J_ref, "D": D, "bins": bins, "clusters": clusters, "votes": votes, "installed": installed, "by": by,
        "n": n, "y": y, "ybar": ybar, "new_J_ref": new_ref, "recycled": recycled,
        "utility": {k: clip(k).utility for k in sorted(shown)},  # hidden from the judge, to score it later
        "verdicts": [{"rival": j, "favorite": standing.favorite, "votes": v, "D": D[j],
                      "utility_of_rival": clip(j).utility, "utility_of_favorite": clip(standing.favorite).utility}
                     for j, v in verdicts.items()],
        # From y_stop on, where the method would stop. Not known if nobody has said what is wanted.
        "favorite_is_wanted": None if np.isnan(liked) else bool(liked >= s.y_stop),
        # At the end of the round. That of the places where exploring ended stands beside them.
        "realized_radius": _farthest(z, spread, standing.favorite),
        "held": held,
        "behaviors": len(set(census.group(z[held], np.nextafter(s.delta, 0)))),
        # A bandwidth that shrinks with the ring would make the score of two rounds incomparable.
        "vendi": vendi(z[held], s.delta / 2), "calls": judge.calls - calls}


def recycle(state, labels, favorite, noise, key, separate=False):
    """Overwrites the two embeddings of some labels by the favorite's plus small noise.

    Everything else stays, as the proposal speaks of the embedding only. That includes the optimizer's
    moments for these rows. What is left in them of the old place moves the new one by about 10
    learning rates at most, which is far less than the noise.

    With `separate` networks an embedding alone says nothing, so the favorite's two networks are copied too, as
    population-based training does. They see their label's embedding like the shared one does, and so the same noise
    on it sets the copy apart. Under RePPO's repulsion a label has a third network, the critic of its signals.
    """
    params = dict(state.params)
    if separate:
        for part in [part for part in ("policy", "critic", "behavior_critic") if part in params]:
            for k in labels:
                params[part] = jax.tree.map(lambda x: x.at[k].set(x[favorite]), params[part])
    for table, key in zip(("policy_label", "critic_label"), jax.random.split(key)):
        for k in labels:
            rows = params[table]
            draw = jax.random.normal(jax.random.fold_in(key, k), rows[k].shape)
            params[table] = rows.at[k].set(rows[favorite] + noise * draw)
    return state._replace(params=params)


class Measured(typing.NamedTuple):
    """One row per label that was run."""
    J: np.ndarray
    J_error: np.ndarray  # the standard error of J
    z: np.ndarray
    spread: np.ndarray
    episodes: list  # per label: returns, whether each episode still ran, and what `record` took


def evaluator(task, env, config, scale, settle=0, record=lambda data: ()):
    """Compiles how a label is measured: new episodes, zero-sampled and without any bonus.

    `task` is an entry of features.TASKS. Returns `evaluate(state, key, episodes, labels)`. Every
    label gets the same start states, so that their returns differ by what they do and not by luck.
    """
    signals, summarize = task
    g_of = signals(env)

    @functools.partial(jax.jit, static_argnums=4)
    def one(params, normalizer, label, key, episodes):
        act = fpopp.policy(params, normalizer, config, env, label=label)
        reward, alive, (g, kept) = evaluation.rollout(env, act, key, episodes, config.episode_length,
                                                      record=lambda data: (g_of(data), record(data)))
        psi = jax.vmap(lambda g, a: summarize(g, a, settle), in_axes=1)(g, alive)
        return (reward * alive).sum(axis=0), features.behavior(psi / scale), alive, kept

    def evaluate(state, key, episodes, labels):
        rows = [jax.device_get(one(state.params, state.normalizer, k, key, episodes)) for k in labels]
        returns = np.array([r[0] for r in rows], float)
        return Measured(returns.mean(axis=1), returns.std(axis=1, ddof=1) / episodes**0.5,
                        np.array([r[1][0] for r in rows], float), np.array([r[1][1] for r in rows], float),
                        [(r[0], r[2], r[3]) for r in rows])
    return evaluate


def save(path, content):
    """Replaces a file in one step. Whenever the run is killed, either the old one is there or the new one."""
    part = path.with_suffix(".part")
    with open(part, "wb") as file:
        pickle.dump(content, file)
        file.flush()
        os.fsync(file.fileno())  # or the new name could reach the disk before the content does
    os.replace(part, path)


def load(path):
    return pickle.loads(path.read_bytes())


def _line(entry):
    return json.dumps(entry, default=lambda x: x.tolist())  # numpy's numbers and arrays


class Run:
    """One run in its own folder. `run` trains until it is done, also from where a killed run stood.

    `evaluate` is what `evaluator` gives, and `clip(state, k, measured)` what the judge is shown of
    label k, or with None in the place of `measured` all that is known of it. The folder gets settings.json,
    checkpoint.pkl, and for every round a line in rounds.jsonl and its policy as policy_000.pkl and so on.
    In the end it gets policy.pkl and result.json.
    `wanted` is the z of the behavior that the hidden preference asks for, where it is known. Only the log uses it.
    """

    def __init__(self, trainer, evaluate, clip, judge, settings, seed, folder, wanted=None):
        self.trainer, self.evaluate, self.clip, self.judge = trainer, evaluate, clip, judge
        self.wanted, self.fixed = wanted, fixed_direction(settings, seed, len(trainer.bonus.scale))
        self.settings, self.seed, self.folder = settings, seed, Path(folder)
        if getattr(judge, "tries", 1) > settings.tries:
            raise ValueError(f"the judge may send a question {judge.tries} times, and Q allows for {settings.tries}")
        # The one that training does not use, as in fpopp.train.
        self.key = jax.random.split(jax.random.PRNGKey(seed), 5)[3]
        config, s = trainer.config, settings
        self.round_steps = ((s.I_e + s.I_s) * config.steps_per_iteration
                            + s.K * (s.N_land + s.N_eval) * config.episode_length)
        self.closing_steps, self.last_steps = s.I_final * config.steps_per_iteration, s.N_eval * config.episode_length
        self.log = self.folder / "rounds.jsonl"
        self.checkpoint = self.folder / "checkpoint.pkl"
        wanted, written = {"seed": seed, **dataclasses.asdict(settings)}, self.folder / "settings.json"
        if self.checkpoint.exists():
            changed = [name for name, value in json.loads(written.read_text()).items() if wanted[name] != value]
            if changed:
                raise ValueError(f"{self.folder} holds a run with another {', '.join(changed)}")
            saved = load(self.checkpoint)
            self.state, self.standing = saved["state"], saved["standing"]
            # Back to before the round that was lost, so that its questions count once.
            judge.restore(saved["judge"])
        else:
            written.write_text(json.dumps(wanted, indent=1))
            self.state = trainer.start(seed, schedule.shares(0.0, s.K, s.w_max, 0))
            self.standing = first(s.K, len(trainer.bonus.scale))
        # The line of a round is written before its checkpoint. If the run was killed in between,
        # the round is done again and writes the same line.
        if self.log.exists():
            lines = self.log.read_bytes().splitlines(keepends=True)
            os.truncate(self.log, sum(map(len, lines[: self.standing.round])))

    def _fit(self, rounds):
        """Whether so many rounds and all that comes after them stay within the simulation budget."""
        return rounds * self.round_steps + self.closing_steps + self.last_steps <= self.settings.simulation_budget

    def end(self):
        """Why no other round starts, or None."""
        s, standing = self.settings, self.standing
        if standing.judged:  # in the last round that fits, if the labels have not converged before
            return schedule.Stop("judged" if self._fit(standing.round + 1) else "simulation budget",
                                 standing.ybar >= s.y_stop)
        return schedule.stop(schedule.confidence(standing.n, s.n0), standing.ybar, s.c_stop, s.y_stop,
                             round_fits(self.judge.calls, s.K, s.M, s.Q, s.tries), self._fit(standing.round + 1))

    def _train(self, iterations, push, w, noise=1.0):
        # One number per label, or the plain noise. Nobody sends the favorite anywhere, with noise as with the push.
        scale = () if self.settings.noise == "fixed" else (
            np.where(np.arange(self.settings.K) == push.favorite, 1.0, noise),)
        for _ in range(iterations):
            self.state, push = spacing.refresh(self.trainer.iterate(self.state, w, push, *scale), push,
                                               self.settings.means_rate)
        return push

    def round(self):
        """One round, from the plan to the checkpoint. Returns its log entry."""
        began, s, before, K = time.perf_counter(), self.settings, self.standing, self.settings.K
        # All that is random is drawn anew from the seed and the round, so nothing has to be saved.
        planned = plan(before, s, np.random.default_rng([self.seed, before.round]), self.fixed)
        key_land, key_eval, key_recycle = jax.random.split(jax.random.fold_in(self.key, before.round), 3)

        push = spacing.explore(before.z, before.spread, before.favorite, planned.rho, planned.beta,
                               planned.beta_epsilon, planned.targets)
        push = self._train(s.I_e, push, planned.w, planned.noise)
        landed = self.evaluate(self.state, key_land, s.N_land, range(K))
        # Without a settle phase its iterations go on exploring. Left out, they would make rounds half as long, and the
        # control would also be judged twice as often as the method.
        if s.settle:
            self._train(s.I_s, spacing.settle(push, landed.z, landed.spread), planned.w)
        else:
            self._train(s.I_s, push, planned.w, planned.noise)
        measured = self.evaluate(self.state, key_eval, s.N_eval, range(K))
        self.standing, decided = decide(before, measured.J, measured.z, measured.spread,
                                        lambda k: self.clip(self.state, k, measured), self.judge, s,
                                        final=not self._fit(before.round + 2))
        # As it was measured, for the animation of the search (Section 7.4). The critic is large and not needed there.
        self._keep_policy(f"policy_{before.round:03}.pkl", ("policy", "policy_label"))
        generated = {}
        if self.trainer.generator:
            generated["generator"] = jax.device_get(self.trainer.generator.log(self.state))
        self.state = recycle(self.state, decided["recycled"], self.standing.favorite, s.recycle_noise, key_recycle,
                             self.trainer.config.separate)
        if self.trainer.generator:
            self.state = self.trainer.generator.forget(self.state, decided["recycled"])

        end = self.end()
        # The z of a favorite without a behavior is a row of zeros, from where no way leads anywhere.
        wanted = self.wanted if np.isfinite(before.spread[before.favorite]) else None
        # Everything down to the targets is what this round ran with. Its n, ybar and new_J_ref are for the next.
        entry = {
            "round": before.round, "favorite": before.favorite, "c": planned.c, "x": planned.x, "rho": planned.rho,
            "beta": planned.beta, "beta_epsilon": planned.beta_epsilon, "noise": planned.noise, "w": planned.w,
            "g": planned.direction.g, "accuracy": planned.direction.accuracy, "eta": planned.direction.eta,
            "cosine": direction.cosine(planned.direction.g, before.z[before.favorite], wanted),
            "targets": {k: t for k, t in enumerate(planned.targets) if np.isfinite(t).all()},
            "landed": {"J": landed.J, "z": landed.z, "spread": landed.spread,
                       "realized_radius": _farthest(landed.z, landed.spread, before.favorite)},
            "J": measured.J, "J_error": measured.J_error, "z": measured.z, "spread": measured.spread,
            **decided, **generated, "total_calls": self.judge.calls, "stop": end and end.reason,
            "steps": self.standing.round * self.round_steps, "seconds": time.perf_counter() - began}
        with open(self.log, "a") as file:
            file.write(_line(entry) + "\n")
            file.flush()
            os.fsync(file.fileno())
        save(self.checkpoint, {"standing": self.standing, "state": jax.device_get(self.state),
                               "judge": self.judge.state()})
        return entry

    def _keep_policy(self, name, parts):
        """Writes what fpopp.policy needs, with the favorite's label."""
        save(self.folder / name, {"params": jax.device_get({part: self.state.params[part] for part in parts}),
                                  "normalizer": jax.device_get(self.state.normalizer),
                                  "label": self.standing.favorite})

    def _close(self):
        """The closing stage (Section 5.9): every robot follows the favorite, and nothing is added to the reward."""
        s, standing = self.settings, self.standing
        # Also the robots that are in the middle of an episode.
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
        standing, steps = self.standing, self.standing.round * self.round_steps + self.last_steps
        if end.acceptable:
            self._close()
            steps += self.closing_steps
        last = self.evaluate(self.state, jax.random.fold_in(self.key, standing.round), self.settings.N_eval,
                             [standing.favorite])
        result = {"stop": end.reason, "acceptable": end.acceptable, "rounds": standing.round,
                  "favorite": standing.favorite, "n": standing.n, "ybar": standing.ybar, "J_ref": standing.J_ref,
                  "J": last.J[0], "J_error": last.J_error[0], "z": last.z[0], "spread": last.spread[0],
                  # A favorite can lose its return after it was installed, and stopping does not look at that.
                  "slipped": bool(not last.J[0] >= standing.J_ref - self.settings.epsilon),
                  "calls": self.judge.calls, "steps": steps}
        self._keep_policy("policy.pkl", tuple(self.state.params))
        part = path.with_suffix(".part")
        part.write_text(_line(result))
        os.replace(part, path)
        return json.loads(path.read_text())


class Files(typing.NamedTuple):
    """configs/rounds.yaml and everything it builds on."""
    config: dict
    plan: dict  # learners.yaml
    census: dict  # census.yaml, for epsilon, delta and how a policy is measured
    scales: dict
    settle: dict


def scales(folder):
    """What the features of every task are divided by, and how many steps at the start they leave out."""
    measured = json.loads((folder / "feature_scales.json").read_text())
    drawn = configs.read(folder / "feature_scales.yaml")["tasks"]
    return {k: np.array(v) for k, v in measured.items()}, {k: c.get("settle", 0) for k, c in drawn.items()}


def read(path):
    """Reads configs/rounds.yaml and the files it names."""
    folder, config = path.parent, configs.read(path)
    plan, counted = (configs.read(folder / config[name]) for name in ("policies", "census"))
    return Files(config, plan, counted, *scales(folder))


def preference(config, task):
    """What the simulated judge wants to see on a task."""
    liked, stretch = config["utility"][task], config["utility_stretch"]
    if liked is None:
        raise ValueError(f"nothing says yet what the simulated judge wants to see on {task}")
    if stretch == 1:  # untouched, as working it out again could change the last digit
        return liked
    return [{**term, "high": term["low"] + stretch * (term["high"] - term["low"])} for term in liked]


def learner(files, task):
    """The settings of the task's learner, as fpopp.config_from_dict reads them. Labels are not in them yet."""
    learners, rule = files.plan["tasks"][task]["learners"], files.config["rule"]
    found = learners["fpopp"]
    if rule["policy"] == "gaussian":
        found = gaussian.learner(learners["ppo"], found.get("staggered", False))
    return {**found, "separate": True} if rule["networks"] == "separate" else found


def reference(files, task, rung=None):
    """The top return that the census found for the plain learners on a task and rung."""
    top = files.config["reference_return"][task]
    top = top[rung] if isinstance(top, dict) else top
    if not top:
        raise ValueError(f"there is no reference return for {task}{f', rung {rung}' if rung else ''} yet. It is the "
                         "top return of the census, and epsilon has to be fixed before the run")
    return top


def substitute(files, task, rung=None):
    """The numbers of the published push that stands in the place of ours, or None."""
    config, rule = files.config, files.config["rule"]
    if rule["recognition"] == "smerl":
        return {"R_star": reference(files, task, rung), **config["smerl"]}
    return config["reppo"] if rule["repulsion"] == "reppo" else None


def settings(files, task, rung=None):
    """The numbers for one task and rung. The same rule for all of them, and nothing set by hand per task."""
    config, delta = files.config, files.census["delta"][task]
    epsilon = files.census["tolerance"] * abs(reference(files, task, rung))
    plain = fpopp.config_from_dict(learner(files, task))
    iterations = plain.num_timesteps / plain.steps_per_iteration
    return Settings(
        epsilon=epsilon, delta=delta, rho_min=config["rho_min"] * delta, rho_max=config["rho_max"] * delta,
        e_max=config["e_max"] * epsilon, **{name: max(1, round(config[name] * iterations)) for name in
                                            ("I_e", "I_s", "I_final")},
        simulation_budget=round(config["simulation_budget"] * plain.num_timesteps), **config["rule"])


def prepare(files, task, rung, seed, folder, judge=None, strip=None):
    """The run of one real task. The judge is the simulated one unless another is given.

    `strip` is the task's entry under `strips` in judge_check.yaml, for a judge that looks at pictures.
    """
    config, s = files.config, settings(files, task, rung)
    cell, liked, drawn = files.plan["tasks"][task], preference(config, task), config["wanted"][task]
    env = tasks.load(task, rung)
    training = tasks.load(task, rung, vary_command=True) if cell.get("vary_command") else env
    trained = fpopp.config_from_dict(learner(files, task), {"labels": s.K, "label_dim": config["label_dim"]})
    length, scale, settle = trained.episode_length, files.scales[task], files.settle[task]
    window = round(config["window"] / env.dt) if task in measure.ROBOTS else None
    delivery = {"kernel": spacing.Bonus, "linear": spacing.LinearBonus}[s.delivery]
    bonus = delivery(features.stream(task, length, window, settle), scale, s.K, config["inform_critic"][task])
    recorded, numbers, generator = features.recorded(task, training), substitute(files, task, rung), None
    if s.recognition == "smerl":
        recorded = smerl.Next(recorded, trained.policy_obs)
        generator = smerl.SMERL(trained, numbers.pop("R_star") - s.epsilon, **numbers)
    elif s.repulsion == "reppo":
        generator = reppo.RePPO(trained, bonus.stream, **numbers)
    trainer = fpopp.Trainer(recorded, trained, bonus, generator)
    evaluate = evaluator(features.TASKS[task], env, trained, scale, settle, strips.pose if strip else lambda data: ())
    make_act = lambda env, params: fpopp.policy(*params[:2], trained, env, label=params[2])
    qualities = measure.measurer(task, env, make_act, length, files.census, scale,
                                 evaluation.Push(**cell["push"]) if "push" in cell else None, settle)
    key = jax.random.PRNGKey(files.census["start_seed"])  # the census measures every policy from these start states
    graded = {term["quantity"] for term in liked if "quantity" in term}

    def clip(state, k, measured):
        # In a round nobody reads more than the utility, and the rest would take longer than the round's own
        # measurements. The final policy, for which nothing is `measured`, gets all of it.
        hidden = qualities((state.params, state.normalizer, k), key, None if measured is None else graded)
        drawing = strips.of_label(env.mj_model, *measured.episodes[k], strip) if strip else None
        return Clip(utility(hidden, liked), drawing, hidden)
    wanted = None if drawn is None else np.asarray(references.MOTIONS[task]()[drawn]) / scale
    return Run(trainer, evaluate, clip, judge or SimulatedJudge(config["p"], seed), s, seed, folder, wanted)
