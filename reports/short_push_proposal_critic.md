# Short push proposal critic

Runs finished: 5 of 12. Not finished: point_mass, seed 1, push off (rounds so far: 3). Never started: 6. Code: b3d0a5c with changes that were not committed (6 runs).

- `push on`: the final policy was inside the band in 3 of 3 runs, the labels held more than one behavior at the end in 0 and none in 0. Why they stopped: the simulation budget is spent (3).
- `push off`: the final policy was inside the band in 2 of 2 runs, the labels held more than one behavior at the end in 0 and none in 0. Why they stopped: the simulation budget is spent (2).

## What every run ended in

Return, band and utility are those of the final policy, after the closing stage. Inside the band means a
return of at most epsilon below the best that any favorite had. The hidden utility is 0 for the unwanted and 1 for the
wanted one of two motions (configs/rounds.yaml), and neither the reward nor the method sees it. A behavior counts as
the wanted one from y_stop on, the grade at which the method may stop. An arm without a judge is not asked about it.

| Task | Arm | Seed | Why it stopped | Return | Inside the band | Wanted behavior at the end | Hidden utility | First the favorite after round | Rounds | Judge's calls | Switches by return | By the judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| point_mass | push on | 0 | the simulation budget is spent | 86.0 | yes | - | - | - | 20 | 0 | 0 | 0 |
| point_mass | push off | 0 | the simulation budget is spent | 86.4 | yes | - | - | - | 20 | 0 | 1 | 0 |
| point_mass | push on | 1 | the simulation budget is spent | 85.9 | yes | - | - | - | 20 | 0 | 0 | 0 |
| point_mass | push off | 1 | not finished | - | - | - | - | - | 3 | 0 | 0 | 0 |
| walker, reward level 1 | push on | 0 | the simulation budget is spent | 981.9 | yes | - | - | - | 20 | 0 | 0 | 0 |
| walker, reward level 1 | push off | 0 | the simulation budget is spent | 983.6 | yes | - | - | - | 20 | 0 | 2 | 0 |

## What the labels held

Measured after the last round. A label is held if its return is within epsilon of the best that any favorite
had and its episodes are alike (spread of at most half a delta). Two labels are two behaviors if they are at least delta
apart. The Vendi score counts the same thing without a sharp limit. The distance is in units of delta. The favorite has
left its place if it ended a round at least delta from where it was one round before.

| Task | Arm | Seed | Behaviors held | Labels held | Vendi score | Farthest two labels | Rounds in which the favorite left its place | Behaviors held, round by round |
|---|---|---|---|---|---|---|---|---|
| point_mass | push on | 0 | 1 | 4 of 4 | 1.08 | 0.14 | 2 of 19 | 1 1 1 1 1 1 1 0 1 1 1 1 1 1 1 1 1 1 1 1 |
| point_mass | push off | 0 | 1 | 4 of 4 | 1.00 | 0.02 | 1 of 19 | 1 1 1 0 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 |
| point_mass | push on | 1 | 1 | 4 of 4 | 1.06 | 0.12 | 1 of 19 | 1 1 1 1 1 1 0 0 1 1 1 1 1 1 1 1 1 1 1 1 |
| point_mass | push off | 1 | 1 | 4 of 4 | 1.02 | 0.06 | 0 of 2 | 1 1 1 |
| walker, reward level 1 | push on | 0 | 1 | 4 of 4 | 1.66 | 0.52 | 5 of 19 | 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 |
| walker, reward level 1 | push off | 0 | 1 | 4 of 4 | 1.24 | 0.26 | 4 of 19 | 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 |

## Benchmark

Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per round, so convergence is seen a round late at most. Steps and time include all measurements. A run that was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest final return in this table.

### point_mass

| Quantity | plain FPO++ | push on | push off |
|---|---|---|---|
| Seeds | 10 | 2 | 1 |
| Final return | 84.5 ± 0.3 | 85.9 ± 0.1 | 86.4 (1 seed) |
| Time to convergence (s) | 208 ± 41 | 404 ± 2 | 346 (1 seed) |
| Iterations to convergence | 103 ± 0 | 158 ± 0 | 133 (1 seed) |
| Simulator steps to convergence | 25,313,280 ± 0 | 38,754,560 ± 0 | 32,792,320 (1 seed) |
| Return on held-out starts | 84.4 ± 0.3 | 85.8 ± 0.0 | 86.2 (1 seed) |
| Return under a push | not measured | not measured | not measured |
| Return under changed friction | not measured | not measured | not measured |
| Distance from the best | 1.9 ± 0.3 | 0.5 ± 0.1 | 0.0 (1 seed) |
| Peak GPU memory (MiB) | 2,016 ± 9 | 2,010 ± 0 | 2,010 (1 seed) |
| GPU-hours per run | 0.067 ± 0.013 | 0.171 ± 0.000 | 0.171 (1 seed) |
| CPU time per run (s) | 247 ± 45 | 633 ± 1 | 635 (1 seed) |

### walker, reward level 1

| Quantity | plain FPO++ | push on | push off |
|---|---|---|---|
| Seeds | 10 | 1 | 1 |
| Final return | 967.9 ± 7.8 | 981.9 (1 seed) | 983.6 (1 seed) |
| Time to convergence (s) | 873 ± 74 | 1,416 (1 seed) | 1,254 (1 seed) |
| Iterations to convergence | 298 ± 13 | 373 (1 seed) | 336 (1 seed) |
| Simulator steps to convergence | 73,359,360 ± 3,301,793 | 91,673,600 (1 seed) | 82,506,240 (1 seed) |
| Return on held-out starts | 969.7 ± 5.9 | 981.4 (1 seed) | 982.5 (1 seed) |
| Return under a push | 962.8 ± 6.1 | 978.5 (1 seed) | 980.2 (1 seed) |
| Return under changed friction | 954.0 ± 6.9 | 976.4 (1 seed) | 977.7 (1 seed) |
| Distance from the best | 15.7 ± 7.8 | 1.7 (1 seed) | 0.0 (1 seed) |
| Peak GPU memory (MiB) | 1,511 ± 3 | 1,564 (1 seed) | 1,564 (1 seed) |
| GPU-hours per run | 0.295 ± 0.024 | 0.788 (1 seed) | 0.781 (1 seed) |
| CPU time per run (s) | 1,083 ± 91 | 2,857 (1 seed) | 2,834 (1 seed) |
