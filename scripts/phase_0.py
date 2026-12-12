"""Phase 0: times the simulator, trains one PPO example, writes the report."""

import argparse
import functools
import json
import resource
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import warp as wp
import yaml
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import registry, wrapper
from mujoco_playground.config import dm_control_suite_params

from tb_fpo.benchmark import GpuMemory, convergence_index
from tb_fpo.runlog import REPO, package_versions, start_run

REPORTED = ["mujoco", "mujoco-mjx", "warp-lang", "playground", "brax", "jax", "jaxlib",
            "flax", "optax", "numpy"]


def time_simulator(env_name, impl, num_envs, control_steps, seed):
    env = registry.load(env_name, config_overrides={"impl": impl})
    step = jax.vmap(env.step)

    @jax.jit
    def rollout(state, key):
        def body(state, key):
            action = jax.random.uniform(key, (num_envs, env.action_size), minval=-1, maxval=1)
            return step(state, action), None
        return jax.lax.scan(body, state, jax.random.split(key, control_steps))[0]

    key_reset, key_warm, key_run = jax.random.split(jax.random.PRNGKey(seed), 3)
    state = jax.jit(jax.vmap(env.reset))(jax.random.split(key_reset, num_envs))
    # The first call compiles. Only the second is timed.
    state = jax.block_until_ready(rollout(state, key_warm))
    start = time.perf_counter()
    jax.block_until_ready(rollout(state, key_run))
    rate = num_envs * control_steps / (time.perf_counter() - start)
    return {"impl": impl, "num_envs": num_envs, "control_steps_per_s": rate,
            "physics_steps_per_s": rate * env.n_substeps}


def train_ppo(env_name, impl, num_timesteps, seed):
    settings = dict(dm_control_suite_params.brax_ppo_config(env_name))
    settings["num_timesteps"] = num_timesteps
    factory = settings.pop("network_factory", None)
    if factory:
        settings["network_factory"] = functools.partial(ppo_networks.make_ppo_networks, **factory)
    load = lambda: registry.load(env_name, config_overrides={"impl": impl})
    curve, start = [], time.perf_counter()

    def progress(steps, metrics):
        curve.append({"steps": int(steps), "seconds": time.perf_counter() - start,
                      "return": float(metrics["eval/episode_reward"]),
                      "return_std": float(metrics["eval/episode_reward_std"])})
        print(curve[-1], flush=True)

    with GpuMemory() as memory:
        ppo.train(environment=load(), eval_env=load(), progress_fn=progress, seed=seed,
                  wrap_env_fn=wrapper.wrap_for_brax_training, **settings)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {"curve": curve, "wall_seconds": time.perf_counter() - start,
            "gpu_memory_mib": memory.peak - memory.baseline,
            "cpu_seconds": usage.ru_utime + usage.ru_stime}


def write_report(path, config, timing, result, run_dir):
    versions = package_versions()
    curve = result["curve"]
    hit = curve[convergence_index([p["return"] for p in curve])]
    lines = ["# Phase 0: setup", "",
             f"Device: {jax.devices()[0].device_kind}. Run: `{run_dir.relative_to(REPO)}`.", "",
             "## Installed versions", "", "| Package | Version |", "|---|---|"]
    lines += [f"| {p} | {versions[p]} |" for p in REPORTED]
    lines += ["", f"## Simulator speed ({config['env']}, random actions)", "",
              "One control step is one policy action and several physics steps.", "",
              "| Physics backend | Parallel robots | Control steps/s | Physics steps/s |",
              "|---|---|---|---|"]
    lines += [f"| {t['impl']} | {t['num_envs']} | {t['control_steps_per_s']:,.0f} | "
              f"{t['physics_steps_per_s']:,.0f} |" for t in timing]
    lines += ["", "## Playground PPO example", "",
              f"{config['env']}, {config['ppo']['impl']} backend, Playground's own settings, "
              f"1 seed. This checks that training works. It is not a benchmark result.", "",
              "| Quantity | Value |", "|---|---|",
              f"| Final return | {curve[-1]['return']:.1f} (std over evaluation episodes "
              f"{curve[-1]['return_std']:.1f}) |",
              f"| Time to convergence | {hit['seconds']:.0f} s |",
              f"| Simulator steps to convergence | {hit['steps']:,} |",
              f"| Total | {curve[-1]['steps']:,} steps in {result['wall_seconds']:.0f} s |",
              f"| Peak GPU memory | {result['gpu_memory_mib']:,} MiB |",
              f"| CPU time (whole script) | {result['cpu_seconds']:.0f} s |", "",
              "| Simulator steps | Seconds | Return |", "|---|---|---|"]
    lines += [f"| {p['steps']:,} | {p['seconds']:.0f} | {p['return']:.1f} |" for p in curve]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    config = yaml.safe_load(parser.parse_args().config.read_text())
    wp.config.quiet = True
    run_dir = start_run("phase_0", config, config["seed"])
    t = config["timing"]
    timing = []
    for impl in t["impls"]:
        for num_envs in t["num_envs"]:
            timing.append(time_simulator(config["env"], impl, num_envs, t["control_steps"], config["seed"]))
            print(timing[-1], flush=True)
    result = train_ppo(config["env"], config["ppo"]["impl"], config["ppo"]["num_timesteps"], config["seed"])
    (run_dir / "results.json").write_text(json.dumps({"timing": timing, "ppo": result}, indent=2))
    write_report(REPO / "reports" / "phase_0.md", config, timing, result, run_dir)


if __name__ == "__main__":
    main()
