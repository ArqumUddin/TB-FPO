"""Measures what every entry of the feature vectors is divided by, and stores it."""

import argparse
import json
from pathlib import Path

import jax
import yaml

from tb_fpo import features, tasks
from tb_fpo.runlog import start_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    target = args.config.with_suffix(".json")
    if target.exists():
        # New scales would silently change the meaning of every distance already reported.
        raise SystemExit(f"{target} exists. Delete it first if you really want new scales.")
    config = yaml.safe_load(args.config.read_text())
    run_dir = start_run(args.config.stem, config, config["seed"])
    key, result = jax.random.PRNGKey(config["seed"]), {}
    for name, c in config["tasks"].items():
        env = tasks.load(name, c.get("rung"))
        result[name] = features.scales(name, env, key, c["episodes"], c["length"],
                                        c.get("settle", 0)).tolist()
        print(name, [f"{x:.4g}" for x in result[name]], flush=True)
    text = json.dumps(result, indent=1)
    (run_dir / "result.json").write_text(text)
    target.write_text(text + "\n")


if __name__ == "__main__":
    main()
