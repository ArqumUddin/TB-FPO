"""Reads a config, which can be another one with a few changes.

    based_on: phase_3.yaml           # in the same folder
    leave_out: [tasks.push_t]        # what it does not take over
    tasks: {walker: [1]}             # what it has instead

So a smaller plan says in a few lines how it differs from the full one, and the two cannot drift apart.
"""

import yaml


def _laid_over(base, changes):
    return {**base, **{k: _laid_over(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
                       for k, v in changes.items()}}


def _without(config, path, whose):
    name, *rest = path
    if not isinstance(config, dict) or name not in config:
        raise ValueError(f"{whose} has no {name} to leave out")
    return ({**config, name: _without(config[name], rest, whose)} if rest
            else {k: v for k, v in config.items() if k != name})


def read(path):
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or "based_on" not in config:
        return config
    whose, left_out = config.pop("based_on"), config.pop("leave_out", [])
    base = read(path.parent / whose)
    # A misspelled name would otherwise change nothing, and nobody would notice.
    if unknown := config.keys() - base.keys():
        raise ValueError(f"{path.name} changes {', '.join(sorted(unknown))}, which {whose} does not have")
    for name in left_out:
        base = _without(base, name.split("."), whose)
    return _laid_over(base, config)
