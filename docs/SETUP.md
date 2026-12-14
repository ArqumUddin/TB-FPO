# Setup

Needs Linux, an NVIDIA GPU with a driver that supports CUDA 13 (580 or newer), and
Miniforge. CUDA itself comes with the Python packages.

Rebuild the environment from nothing, from the repository root:

```bash
conda env remove -n tb-fpo -y     # only if it already exists
conda env create -f environment.yml
conda activate tb-fpo
# Install what uv.lock says. --inexact: uv must leave alone what conda installed (uv itself, pip).
UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" uv sync --locked --inexact
# Fetch the robot models, 2 GB, at the commit Playground pins. It would otherwise do so in the middle of a run.
python -c "from mujoco_playground._src import mjx_env; mjx_env.ensure_menagerie_exists()"
```

Conda provides Python, uv and ffmpeg. Every Python package comes from `uv.lock`.

To change a package, edit `pyproject.toml`, run `uv lock`, then the two commands above, and
commit both files. Do not use `pip install` or `conda install` for Python packages.

## Commands

Everything starts with `python main.py`, from the repository root. `python main.py --help` lists the commands, and
`python main.py run --help` the options of one.

```bash
python main.py train --config configs/learners.yaml     # the plain learners
python main.py census --config configs/census.yaml      # more seeds of them, and which behaviors tie
python main.py run --config configs/method.yaml         # any config with arms
python main.py report --config configs/method.yaml      # only the report, from the runs there are
python main.py animate runs/method/seed0-...            # a video of the search of one run
```

All of them skip what is finished. `run` also goes on with what was interrupted, while `train` and `census` start such a
run again. A run's folder is `runs/<config>/`, and its report `reports/<config>.md`. `main.py` keeps JAX from reserving
most of the GPU's memory, as Warp needs some of it.

## Why these versions

- **MuJoCo 4.0.1** is the newest 4.0.x release.
- **Playground 0.2.0** is the last JAX release. Playground 1.x also supports MuJoCo 4.0,
  but it is a PyTorch rewrite without the walker.
- **JAX 0.9.2** is held back by Brax 0.14.2, whose PPO calls a function that fails on
  JAX 0.10.2, 0.11.2 and 0.12.1.
- **Warp 1.18.0** is the version that MJX 4.0.1 asks for.
