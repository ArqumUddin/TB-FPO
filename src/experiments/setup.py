"""What configs/rounds.yaml and the files it builds on say, and how a run of the method is put together from them."""

import json
import typing

import jax
import numpy as np

from src.behavior import evaluation, features, measure, references
from src.experiments import configs
from src.learners import fpopp, gaussian
from src.method import reppo, rounds, smerl, spacing
from src.method.judge import Clip, SimulatedJudge, utility
from src.tasks import tasks
from src.vlm import strips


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
    return rounds.Settings(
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
    evaluate = rounds.evaluator(features.TASKS[task], env, trained, scale, settle,
                                strips.pose if strip else lambda data: ())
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
    return rounds.Run(trainer, evaluate, clip, judge or SimulatedJudge(config["p"], seed), s, seed, folder, wanted)
