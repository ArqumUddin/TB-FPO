# Phase 0: setup

Device: NVIDIA GeForce RTX 5080. Run: `runs/phase_0/seed0-20261212-191104-g33la2hj`.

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
| jax | 1024 | 187,749 | 1,877,491 |
| jax | 2048 | 179,499 | 1,794,991 |
| jax | 4096 | 228,716 | 2,287,157 |
| jax | 8192 | 264,522 | 2,645,225 |
| warp | 1024 | 353,903 | 3,539,032 |
| warp | 2048 | 688,890 | 6,888,905 |
| warp | 4096 | 1,158,341 | 11,583,411 |
| warp | 8192 | 1,647,708 | 16,477,082 |

## Playground PPO example

WalkerWalk, warp backend, Playground's own settings, 1 seed. This checks that training works. It is not a benchmark result.

| Quantity | Value |
|---|---|
| Final return | 969.8 (std over evaluation episodes 12.0) |
| Time to convergence | 143 s |
| Simulator steps to convergence | 39,321,600 |
| Total | 88,473,600 steps in 275 s |
| Peak GPU memory | 2,042 MiB |
| CPU time | 295 s |

| Simulator steps | Seconds | Return |
|---|---|---|
| 0 | 14 | 33.2 |
| 9,830,400 | 65 | 193.1 |
| 19,660,800 | 91 | 537.4 |
| 29,491,200 | 117 | 865.4 |
| 39,321,600 | 143 | 957.8 |
| 49,152,000 | 170 | 962.5 |
| 58,982,400 | 196 | 966.1 |
| 68,812,800 | 222 | 968.4 |
| 78,643,200 | 248 | 969.0 |
| 88,473,600 | 274 | 969.8 |
