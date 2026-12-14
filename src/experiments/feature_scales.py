"""Measures what every entry of the feature vectors is divided by, and stores it.

Entries that a feature got after the file was written are measured and added. What is in the
file already stays as it is.
"""

import json

import jax
import jax.numpy as jnp

from src.behavior import features
from src.experiments import configs
from src.experiments.runlog import start_run
from src.tasks import tasks


def size(name, env):
    """How many entries the feature of a task has today."""
    act = lambda obs, key: jnp.zeros((1, env.action_size))
    run = lambda key: features.episodes(name, env, act, key, 1, features.SNAPSHOTS.get(name, 1))[1]
    return jax.eval_shape(run, jax.random.PRNGKey(0)).shape[1]


def measure_missing(config_path):
    target, config = config_path.with_suffix(".json"), configs.read(config_path)
    stored = json.loads(target.read_text()) if target.exists() else {}
    envs = {name: tasks.load(name, c.get("rung")) for name, c in config["tasks"].items()}
    lacking = [name for name, env in envs.items() if len(stored.get(name, [])) < size(name, env)]
    if not lacking:
        # New scales would silently change the meaning of every distance already reported.
        raise SystemExit(f"{target} has every entry. Delete it first if you really want new scales.")
    run_dir = start_run(config_path.stem, config, config["seed"])
    key, result, again = jax.random.PRNGKey(config["seed"]), dict(stored), {}
    for name in lacking:
        c, known = config["tasks"][name], stored.get(name, [])
        measured = features.scales(name, envs[name], key, c["episodes"], c["length"], c.get("settle", 0)).tolist()
        result[name] = known + measured[len(known) :]
        again[name] = measured
        print(name, "new:", [f"{x:.4g}" for x in measured[len(known) :]], flush=True)
        if known:  # the same rule gives about the same numbers, or the new ones do not belong to them
            print(name, "known ones, now / stored:", [f"{x / y:.3f}" for x, y in zip(measured, known)], flush=True)
    (run_dir / "result.json").write_text(json.dumps(again, indent=1))
    target.write_text(json.dumps(result, indent=1) + "\n")
