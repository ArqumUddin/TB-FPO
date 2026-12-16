"""What configs/rounds.yaml and the files it builds on say, and how a run of the method is put together from them."""

import json
import typing

import jax
import numpy as np

from src.behavior import evaluation, features, measure, quality, references
from src.experiments import configs
from src.learners import fpopp, gaussian
from src.method import reppo, rounds, smerl, spacing
from src.method.judge import Clip, SimulatedJudge, utility
from src.tasks import tasks
from src.vlm import strips


class Files(typing.NamedTuple):
    """configs/rounds.yaml and what it builds on: learners.yaml as `plan`, census.yaml, and the feature scales."""
    config: dict
    plan: dict
    census: dict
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


def utility_terms(config, task):
    """The terms of a task's hidden utility, or None. The config's `utility` may name one of its `utilities` instead."""
    found = config["utility"][task]
    if not isinstance(found, str):
        return found
    if found not in config.get("utilities", {}):
        raise ValueError(f"the hidden utility of {task} is named {found}, which is none of "
                         f"{', '.join(config.get('utilities', {}))}")
    return config["utilities"][found]


def preference(config, task):
    """What the simulated judge wants to see on a task."""
    terms, stretch = utility_terms(config, task), config["utility_stretch"]
    if terms is None:
        raise ValueError(f"nothing says yet what the simulated judge wants to see on {task}")
    if stretch == 1:
        return terms
    return [{**term, "high": term["low"] + stretch * (term["high"] - term["low"])} for term in terms]


def learner(files, task):
    """The settings of the task's learner, as fpopp.config_from_dict reads them. Labels are not in them yet. The
    rule's choices of network are in them only where they are not the default, so that older runs read as before."""
    learners, rule = files.plan["tasks"][task]["learners"], files.config["rule"]
    found = learners["fpopp"]
    if rule["policy"] == "gaussian":
        found = gaussian.learner(learners["ppo"], found.get("staggered", False))
    if rule.get("label_every_layer"):
        found = {**found, "label_every_layer": True}
    return {**found, "separate": True} if rule["networks"] == "separate" else found


def reference(files, task, level=None):
    """The top return that the census found for the plain learners on a task and level."""
    top = files.config["reference_return"][task]
    top = top[level] if isinstance(top, dict) else top
    if not top:
        raise ValueError(f"there is no reference return for {task}{f', level {level}' if level else ''} yet. It is the "
                         "top return of the census, and epsilon has to be fixed before the run")
    return top


def substitute(files, task, level=None):
    """The numbers of the published push that stands in the place of ours, or None."""
    config, rule = files.config, files.config["rule"]
    if rule["recognition"] == "smerl":
        return {"R_star": reference(files, task, level), **config["smerl"]}
    return config["reppo"] if rule["repulsion"] == "reppo" else None


def settings(files, task, level=None):
    """The numbers for one task and level. The same rule for all of them, and nothing set by hand per task."""
    config, delta = files.config, files.census["delta"][task]
    epsilon = files.census["tolerance"] * abs(reference(files, task, level))
    plain = fpopp.config_from_dict(learner(files, task))
    iterations = plain.num_timesteps / plain.steps_per_iteration
    return rounds.Settings(
        epsilon=epsilon, delta=delta, rho_min=config["rho_min"] * delta, rho_max=config["rho_max"] * delta,
        e_max=config["e_max"] * epsilon, **{name: max(1, round(config[name] * iterations)) for name in
                                            ("I_e", "I_s", "I_final")},
        simulation_budget=round(config["simulation_budget"] * plain.num_timesteps), **config["rule"],
        **({"J_top": float(reference(files, task, level))} if config["rule"]["n_open"] else {}))


def limping(files, task, env, settle):
    """How much a robot limps (`quality.limp`), from what a round records of its episodes, for the log of a run whose
    labels can die. None for a scene."""
    if task not in measure.ROBOTS:
        return None
    stride = round(files.census["stride"] / env.dt)
    return lambda g, alive: quality.limp(**measure.feet(task, env, g), alive=alive, settle=settle, stride=stride)["limp"]


def prepare(files, task, level, seed, folder, judge=None, strip=None):
    """The run of one real task, with the simulated judge unless another is given and the `strip` that it looks at."""
    config, s = files.config, settings(files, task, level)
    cell, liked, drawn = files.plan["tasks"][task], preference(config, task), config["wanted"][task]
    env = tasks.load(task, level)
    training = tasks.load(task, level, vary_command=True) if cell.get("vary_command") else env
    trained = fpopp.config_from_dict(learner(files, task), {"labels": s.K, "label_dim": config["label_dim"]})
    length, scale, settle = trained.episode_length, files.scales[task], files.settle[task]
    window = round(config["window"] / env.dt) if task in measure.ROBOTS else None
    delivery = {"kernel": spacing.Bonus, "linear": spacing.LinearBonus}[s.delivery]
    bonus = delivery(features.stream(task, length, window, settle), scale, s.K, config["inform_critic"][task])
    recorded, numbers, generator = features.recorded(task, training), substitute(files, task, level), None
    if s.recognition == "smerl":
        recorded = smerl.Next(recorded, trained.policy_obs)
        generator = smerl.SMERL(trained, numbers.pop("R_star") - s.epsilon, **numbers)
    elif s.repulsion == "reppo":
        generator = reppo.RePPO(trained, bonus.stream, **numbers)
    trainer = fpopp.Trainer(recorded, trained, bonus, generator)
    evaluate = rounds.evaluator(features.TASKS[task], env, trained, scale, settle,
                                strips.pose if strip else lambda data: (), config["evaluation_batch"],
                                limping(files, task, env, settle) if s.K_min is not None else None)
    make_act = lambda env, params: fpopp.policy(*params[:2], trained, env, label=params[2])
    qualities = measure.measurer(task, env, make_act, length, files.census, scale,
                                 evaluation.Push(**cell["push"]) if "push" in cell else None, settle)
    key = jax.random.PRNGKey(files.census["start_seed"])
    graded = {term["quantity"] for term in liked if "quantity" in term}

    def clip(state, k, measured):
        hidden = qualities((state.params, state.normalizer, k), key, None if measured is None else graded)
        drawing = strips.of_label(env.mj_model, *measured.episodes[k], strip) if strip and measured else None
        return Clip(utility(hidden, liked), drawing, hidden)
    wanted = None if drawn is None else np.asarray(references.MOTIONS[task]()[drawn]) / scale
    return rounds.Run(trainer, evaluate, clip, judge or SimulatedJudge(config["p"], seed), s, seed, folder, wanted)
