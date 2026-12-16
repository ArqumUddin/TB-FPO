# Short push

Runs finished: 12 of 12. Code: b3d0a5c with changes that were not committed (6 runs), 58094a4 with changes that were not committed (6 runs).

- `push on`: the final policy was inside the band in 6 of 6 runs, the labels held more than one behavior at the end in 3 and none in 0. Why they stopped: the simulation budget is spent (6).
- `push off`: the final policy was inside the band in 6 of 6 runs, the labels held more than one behavior at the end in 0 and none in 0. Why they stopped: the simulation budget is spent (6).

## What every run ended in

Return, band and utility are those of the final policy, after the closing stage. Inside the band means a
return of at most epsilon below the best that any favorite had. The hidden utility is 0 for the unwanted and 1 for the
wanted one of two motions (configs/rounds.yaml), and neither the reward nor the method sees it. A behavior counts as
the wanted one from y_stop on, the grade at which the method may stop. An arm without a judge is not asked about it.

| Task | Arm | Seed | Why it stopped | Return | Inside the band | Wanted behavior at the end | Hidden utility | First the favorite after round | Rounds | Judge's calls | Switches by return | By the judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| point_mass | push on | 0 | the simulation budget is spent | 85.8 | yes | - | - | - | 20 | 0 | 1 | 0 |
| point_mass | push off | 0 | the simulation budget is spent | 86.4 | yes | - | - | - | 20 | 0 | 1 | 0 |
| point_mass | push on | 1 | the simulation budget is spent | 85.6 | yes | - | - | - | 20 | 0 | 0 | 0 |
| point_mass | push off | 1 | the simulation budget is spent | 86.3 | yes | - | - | - | 20 | 0 | 0 | 0 |
| point_mass | push on | 2 | the simulation budget is spent | 85.4 | yes | - | - | - | 20 | 0 | 1 | 0 |
| point_mass | push off | 2 | the simulation budget is spent | 86.3 | yes | - | - | - | 20 | 0 | 1 | 0 |
| walker, reward level 1 | push on | 0 | the simulation budget is spent | 982.6 | yes | - | - | - | 20 | 0 | 0 | 0 |
| walker, reward level 1 | push off | 0 | the simulation budget is spent | 982.9 | yes | - | - | - | 20 | 0 | 0 | 0 |
| walker, reward level 1 | push on | 1 | the simulation budget is spent | 982.4 | yes | - | - | - | 20 | 0 | 1 | 0 |
| walker, reward level 1 | push off | 1 | the simulation budget is spent | 981.8 | yes | - | - | - | 20 | 0 | 2 | 0 |
| walker, reward level 1 | push on | 2 | the simulation budget is spent | 979.6 | yes | - | - | - | 20 | 0 | 0 | 0 |
| walker, reward level 1 | push off | 2 | the simulation budget is spent | 980.4 | yes | - | - | - | 20 | 0 | 0 | 0 |

## What the labels held

Measured after the last round. A label is held if its return is within epsilon of the best that any favorite
had and its episodes are alike (spread of at most half a delta). Two labels are two behaviors if they are at least delta
apart. The Vendi score counts the same thing without a sharp limit. The distance is in units of delta. The favorite has
left its place if it ended a round at least delta from where it was one round before.

| Task | Arm | Seed | Behaviors held | Labels held | Vendi score | Farthest two labels | Rounds in which the favorite left its place | Behaviors held, round by round |
|---|---|---|---|---|---|---|---|---|
| point_mass | push on | 0 | 2 | 4 of 4 | 2.03 | 2.25 | 2 of 19 | 1 1 1 1 0 1 1 2 1 1 1 2 2 2 2 2 2 2 2 2 |
| point_mass | push off | 0 | 1 | 4 of 4 | 1.00 | 0.01 | 1 of 19 | 1 1 1 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 |
| point_mass | push on | 1 | 2 | 4 of 4 | 2.02 | 2.28 | 2 of 19 | 1 1 1 1 0 0 1 1 1 1 2 2 2 2 2 2 2 2 2 2 |
| point_mass | push off | 1 | 1 | 4 of 4 | 1.00 | 0.01 | 2 of 19 | 1 1 1 1 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 |
| point_mass | push on | 2 | 2 | 4 of 4 | 2.03 | 2.27 | 1 of 19 | 1 1 1 1 0 1 2 2 2 2 2 2 2 2 2 2 2 2 2 2 |
| point_mass | push off | 2 | 1 | 4 of 4 | 1.00 | 0.01 | 1 of 19 | 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 |
| walker, reward level 1 | push on | 0 | 1 | 1 of 4 | 1.00 | 0.62 | 6 of 19 | 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 |
| walker, reward level 1 | push off | 0 | 1 | 4 of 4 | 1.25 | 0.32 | 5 of 19 | 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 |
| walker, reward level 1 | push on | 1 | 1 | 1 of 4 | 1.00 | 1.90 | 5 of 19 | 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 |
| walker, reward level 1 | push off | 1 | 1 | 4 of 4 | 1.23 | 0.23 | 4 of 19 | 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 |
| walker, reward level 1 | push on | 2 | 1 | 4 of 4 | 1.65 | 0.52 | 4 of 19 | 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 |
| walker, reward level 1 | push off | 2 | 1 | 4 of 4 | 1.31 | 0.30 | 4 of 19 | 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 |

## Benchmark

Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per round, so convergence is seen a round late at most. Steps and time include all measurements. A run that was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest final return in this table.

### point_mass

| Quantity | plain FPO++ | push on | push off |
|---|---|---|---|
| Seeds | 10 | 3 | 3 |
| Final return | 84.5 ± 0.3 | 85.6 ± 0.2 | 86.3 ± 0.1 |
| Time to convergence (s) | 208 ± 41 | 427 ± 69 | 336 ± 55 |
| Iterations to convergence | 103 ± 0 | 166 ± 25 | 133 ± 12 |
| Simulator steps to convergence | 25,313,280 ± 0 | 40,741,973 ± 6,205,696 | 32,792,320 ± 2,981,120 |
| Return on held-out starts | 84.4 ± 0.3 | 85.5 ± 0.1 | 86.2 ± 0.1 |
| Return under a push | not measured | not measured | not measured |
| Return under changed friction | not measured | not measured | not measured |
| Distance from the best | 1.9 ± 0.3 | 0.8 ± 0.2 | 0.1 ± 0.1 |
| Peak GPU memory (MiB) | 2,016 ± 9 | 2,010 ± 0 | 2,010 ± 0 |
| GPU-hours per run | 0.067 ± 0.013 | 0.172 ± 0.002 | 0.168 ± 0.007 |
| CPU time per run (s) | 247 ± 45 | 637 ± 9 | 624 ± 27 |

### walker, reward level 1

| Quantity | plain FPO++ | push on | push off |
|---|---|---|---|
| Seeds | 10 | 3 | 3 |
| Final return | 967.9 ± 7.8 | 981.5 ± 1.7 | 981.7 ± 1.2 |
| Time to convergence (s) | 873 ± 74 | 1,467 ± 230 | 1,400 ± 140 |
| Iterations to convergence | 298 ± 13 | 385 ± 57 | 373 ± 37 |
| Simulator steps to convergence | 73,359,360 ± 3,301,793 | 94,729,387 ± 14,003,374 | 91,673,600 ± 9,167,360 |
| Return on held-out starts | 969.7 ± 5.9 | 981.6 ± 0.4 | 981.8 ± 0.7 |
| Return under a push | 962.8 ± 6.1 | 978.7 ± 1.4 | 978.9 ± 1.1 |
| Return under changed friction | 954.0 ± 6.9 | 977.8 ± 1.1 | 979.9 ± 0.7 |
| Distance from the best | 14.9 ± 7.8 | 1.3 ± 1.7 | 1.2 ± 1.2 |
| Peak GPU memory (MiB) | 1,511 ± 3 | 1,564 ± 0 | 1,564 ± 0 |
| GPU-hours per run | 0.295 ± 0.024 | 0.791 ± 0.012 | 0.778 ± 0.008 |
| CPU time per run (s) | 1,083 ± 91 | 2,868 ± 43 | 2,825 ± 33 |
