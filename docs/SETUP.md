# Setup

Needs Linux, an NVIDIA GPU with a driver that supports CUDA 13 (580 or newer), and
Miniforge. CUDA itself comes with the Python packages. A Mac with Apple Silicon can do everything but train; it has a
section of its own below.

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

Conda provides Python, uv and ffmpeg. Every Python package comes from `uv.lock`. The lock holds two machines:
Linux on x86_64 gets JAX with CUDA 13, and a Mac with Apple Silicon gets plain JAX, which runs on the CPU (see the
section on macOS below). `uv lock` fails if a package has no build for one of the two.

To change a package, edit `pyproject.toml`, run `uv lock`, then the two commands above, and
commit both files. Do not use `pip install` or `conda install` for Python packages.

## Ollama, for the local judges

The open models that the judge benchmark puts beside Claude run under Ollama. It is not a Python package, so it
comes from its own release, checked against the release's checksums, and goes into the environment's own folders.
Removing the environment removes it too.

```bash
conda activate tb-fpo
V=v0.40.22
curl -fsSLO https://github.com/ollama/ollama/releases/download/$V/ollama-linux-amd64.tar.zst
curl -fsSLO https://github.com/ollama/ollama/releases/download/$V/sha256sum.txt
grep ollama-linux-amd64.tar.zst sha256sum.txt | sed 's#\./##' | sha256sum -c -
tar --zstd -xf ollama-linux-amd64.tar.zst -C "$CONDA_PREFIX"
ollama --version
```

Start the server in a terminal of its own, and leave it running while the judges are asked. It listens on this
machine only, at http://127.0.0.1:11434, and keeps the models in `~/.ollama/models`. Then fetch the two models:

```bash
ollama serve
ollama pull qwen3-vl:8b-instruct     # 6.1 GB
ollama pull gemma4:12b               # 7.6 GB
```

A model takes 6 to 10 GB of the GPU while it answers, and training needs the same GPU, so ask the local judges
when nothing is training. A tag can be pushed again with new weights, so the benchmark writes down each model's
exact digest beside its answers.

## macOS, on Apple Silicon

A Mac can do everything but train: ask the local judges and the Claude judges, write the reports, run the tests
that need no GPU, and draw the videos. Training needs an NVIDIA GPU. On a Mac, JAX and Warp have only the CPU, and a
walker run would take many hours instead of about one.

```bash
conda env create -f environment.yml          # the same file: all three packages have Mac builds
conda activate tb-fpo
conda env config vars set MUJOCO_GL=cgl JAX_PLATFORMS=cpu
conda activate tb-fpo                        # again, so that the two settings apply
UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" uv sync --locked --inexact
python -c "from mujoco_playground._src import mjx_env; mjx_env.ensure_menagerie_exists()"
```

`MUJOCO_GL=cgl` has MuJoCo draw with the Mac's own OpenGL. Without it, the strips would ask for EGL, which only Linux
has. `JAX_PLATFORMS=cpu` saves JAX from looking for a GPU that it cannot use.

Ollama for the Mac comes from the same release. Its files sit side by side, so they get a folder of their own:

```bash
V=v0.40.22
curl -fsSLO https://github.com/ollama/ollama/releases/download/$V/ollama-darwin.tgz
curl -fsSLO https://github.com/ollama/ollama/releases/download/$V/sha256sum.txt
grep ollama-darwin.tgz sha256sum.txt | sed 's#\./##' | shasum -a 256 -c -
mkdir -p "$CONDA_PREFIX/lib/ollama"
tar -xzf ollama-darwin.tgz -C "$CONDA_PREFIX/lib/ollama"
ln -sf "$CONDA_PREFIX/lib/ollama/ollama" "$CONDA_PREFIX/bin/ollama"
ollama --version
```

The Mac shares its 48 GB between the CPU and the GPU, so it holds larger judges than the 16 GB card does:

```bash
ollama serve
ollama pull qwen3-vl:8b-instruct          # 6.1 GB, the same as on Linux
ollama pull gemma4:12b                    # 7.6 GB
ollama pull qwen3-vl:32b-instruct         # 20.9 GB
ollama pull gemma4:31b                    # 20.4 GB
```

To let the Mac answer while the Linux machine trains, keep Ollama on the Mac private to the Mac and reach it through
SSH. Turn on Remote Login in the Mac's settings, then on the Linux machine:

```bash
ssh -N -L 11435:127.0.0.1:11434 <user>@<mac>.local
```

The Mac's Ollama is then at http://127.0.0.1:11435 on the Linux machine. Ollama asks for no password, so this is
safer than having it listen on the network.

All of this was checked from Linux only: every locked package has a build for Apple Silicon, uv resolves the lock for
it, and the Ollama release's checksum matches. It has not been run on a Mac yet.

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
- **Ollama 0.40.22** was the newest release on 2026-12-15. Qwen3-VL needs 0.12.7 or newer.
