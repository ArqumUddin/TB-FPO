# Setup

Needs Linux, an NVIDIA GPU with a driver that supports CUDA 13 (580 or newer), and
Miniforge. CUDA itself comes with the Python packages.

Rebuild the environment from nothing, from the repository root:

```bash
conda env remove -n tb-fpo -y     # only if it already exists
conda env create -f environment.yml
conda activate tb-fpo
make sync                         # installs uv.lock, then fetches the robot models (2 GB)
make test
```

Conda provides Python, uv and ffmpeg. Every Python package comes from `uv.lock`.

To change a package, edit `pyproject.toml`, run `uv lock`, then `make sync`, and commit
both files. Do not use `pip install` or `conda install` for Python packages.

`make phase0` reproduces `reports/phase_0.md`.

## Why these versions

- **MuJoCo 4.0.1** is the newest 4.0.x release.
- **Playground 0.2.0** is the last JAX release. Playground 1.x also supports MuJoCo 4.0,
  but it is a PyTorch rewrite without the walker.
- **JAX 0.9.2** is held back by Brax 0.14.2, whose PPO calls a function that fails on
  JAX 0.10.2, 0.11.2 and 0.12.1.
- **Warp 1.18.0** is the version that MJX 4.0.1 asks for.
