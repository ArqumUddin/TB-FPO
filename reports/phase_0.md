# Phase 0: setup

Device: NVIDIA GeForce RTX 5080. Run: `runs/phase_0/seed0-20261212-185058-acm0fmwm`.

## Installed versions

| Package | Version |
|---|---|
| mujoco | 4.0.1 |
| mujoco-mjx | 4.0.1 |
| warp-lang | 1.18.0 |
| playground | 0.2.0 |
| brax | 0.14.2 |
| jax | 0.9.2 |
| jaxlib | 0.9.2 |
| flax | 0.12.6 |
| optax | 0.2.9 |
| numpy | 2.5.5 |

## Simulator speed (WalkerWalk, random actions)

One control step is one policy action and several physics steps.

| Physics backend | Parallel robots | Control steps/s | Physics steps/s |
|---|---|---|---|
| jax | 1024 | 186,589 | 1,865,886 |
| jax | 2048 | 177,777 | 1,777,775 |
| jax | 4096 | 223,475 | 2,234,749 |
| jax | 8192 | 260,892 | 2,608,921 |
| warp | 1024 | 188,566 | 1,885,656 |
| warp | 2048 | 238,551 | 2,385,509 |
| warp | 4096 | 288,347 | 2,883,468 |
| warp | 8192 | 300,072 | 3,000,719 |

## Playground PPO example

WalkerWalk, warp backend, Playground's own settings, 1 seed. This checks that training works. It is not a benchmark result.

| Quantity | Value |
|---|---|
| Final return | 969.0 (std over evaluation episodes 12.5) |
| Time to convergence | 275 s |
| Simulator steps to convergence | 39,321,600 |
| Total | 88,473,600 steps in 563 s |
| Peak GPU memory | 2,046 MiB |
| CPU time | 592 s |

| Simulator steps | Seconds | Return |
|---|---|---|
| 0 | 18 | 32.7 |
| 9,830,400 | 112 | 205.7 |
| 19,660,800 | 166 | 637.9 |
| 29,491,200 | 220 | 933.9 |
| 39,321,600 | 275 | 958.5 |
| 49,152,000 | 330 | 962.6 |
| 58,982,400 | 388 | 961.9 |
| 68,812,800 | 445 | 965.7 |
| 78,643,200 | 503 | 968.1 |
| 88,473,600 | 562 | 969.0 |
