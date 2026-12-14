"""Records what is needed to repeat a run, next to the run's outputs."""

import datetime
import importlib.metadata
import json
import subprocess
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
MAIN = REPO / "main.py"


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def package_versions():
    return dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()))


def start_run(name, config, seed, root=REPO / "runs"):
    """Creates a new run directory holding config.yaml and run.json."""
    # Serialized before anything is created, so a config that cannot be read
    # back fails here and not after hours of training. safe_dump refuses Python
    # objects that plain dump would write in a form safe_load cannot read.
    text = yaml.safe_dump(config, sort_keys=False)
    parent = Path(root) / name
    parent.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now().astimezone()
    # mkdtemp adds a random suffix: parallel seeds can start in the same second.
    run_dir = Path(tempfile.mkdtemp(prefix=f"seed{seed}-{now:%Y%m%d-%H%M%S}-", dir=parent))
    (run_dir / "config.yaml").write_text(text)
    record = {
        "name": name,
        "seed": seed,
        "started": now.isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        # A commit hash alone is misleading if the code that ran was edited.
        "git_dirty": bool(_git("status", "--porcelain")),
        "packages": package_versions(),
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2))
    return run_dir
