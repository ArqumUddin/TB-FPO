# Short labels

Runs finished: 6 of 6. Code: e1b3323 with changes that were not committed (3 runs), ff4168b with changes that were not committed (3 runs).

- `labels`: the final policy was inside the band in 6 of 6 runs, the labels held more than one behavior at the end in 0 and none in 3. Why they stopped: the simulation budget is spent (6).

## What every run ended in

Return, band and utility are those of the final policy, after the closing stage. Inside the band means a
return of at most epsilon below the best that any favorite had. The hidden utility is 0 for the unwanted and 1 for the
wanted one of two motions (configs/rounds.yaml), and neither the reward nor the method sees it. A behavior counts as
the wanted one from y_stop on, the grade at which the method may stop. An arm without a judge is not asked about it.

| Task | Arm | Seed | Why it stopped | Return | Inside the band | Wanted behavior at the end | Hidden utility | First the favorite after round | Rounds | Judge's calls | Switches by return | By the judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| point_mass | labels | 0 | the simulation budget is spent | 83.6 | yes | - | - | - | 10 | 0 | 1 | 0 |
| point_mass | labels | 1 | the simulation budget is spent | 84.3 | yes | - | - | - | 10 | 0 | 0 | 0 |
| point_mass | labels | 2 | the simulation budget is spent | 84.2 | yes | - | - | - | 10 | 0 | 1 | 0 |
| walker, reward level 1 | labels | 0 | the simulation budget is spent | 963.3 | yes | - | - | - | 10 | 0 | 0 | 0 |
| walker, reward level 1 | labels | 1 | the simulation budget is spent | 967.4 | yes | - | - | - | 10 | 0 | 0 | 0 |
| walker, reward level 1 | labels | 2 | the simulation budget is spent | 961.0 | yes | - | - | - | 10 | 0 | 1 | 0 |

## What the labels held

Measured after the last round. A label is held if its return is within epsilon of the best that any favorite
had and its episodes are alike (spread of at most half a delta). Two labels are two behaviors if they are at least delta
apart. The Vendi score counts the same thing without a sharp limit. The distance is in units of delta. The favorite has
left its place if it ended a round at least delta from where it was one round before.

| Task | Arm | Seed | Behaviors held | Labels held | Vendi score | Farthest two labels | Rounds in which the favorite left its place | Behaviors held, round by round |
|---|---|---|---|---|---|---|---|---|
| point_mass | labels | 0 | 1 | 4 of 4 | 1.08 | 0.14 | 1 of 9 | 1 1 1 0 1 1 1 1 1 1 |
| point_mass | labels | 1 | 1 | 4 of 4 | 1.01 | 0.04 | 2 of 9 | 1 1 1 1 0 1 1 1 1 1 |
| point_mass | labels | 2 | 1 | 4 of 4 | 1.04 | 0.10 | 1 of 9 | 1 1 1 1 1 1 1 1 1 1 |
| walker, reward level 1 | labels | 0 | 0 | 0 of 4 | 0.00 | 0.13 | 5 of 9 | 0 0 0 0 0 0 0 0 0 0 |
| walker, reward level 1 | labels | 1 | 0 | 0 of 4 | 0.00 | 0.19 | 4 of 9 | 0 0 0 0 0 0 0 0 0 0 |
| walker, reward level 1 | labels | 2 | 0 | 0 of 4 | 0.00 | 0.31 | 4 of 9 | 0 0 0 0 0 0 0 0 0 0 |

## Benchmark

Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per round, so convergence is seen a round late at most. Steps and time include all measurements. A run that was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest final return in this table.

### point_mass

| Quantity | plain FPO++ | labels |
|---|---|---|
| Seeds | 10 | 3 |
| Final return | 84.5 ± 0.3 | 84.0 ± 0.4 |
| Time to convergence (s) | 208 ± 41 | 272 ± 15 |
| Iterations to convergence | 103 ± 0 | 101 ± 7 |
| Simulator steps to convergence | 25,313,280 ± 0 | 24,842,667 ± 1,721,150 |
| Return on held-out starts | 84.4 ± 0.3 | 84.1 ± 0.4 |
| Return under a push | not measured | not measured |
| Return under changed friction | not measured | not measured |
| Distance from the best | 0.4 ± 0.3 | 0.8 ± 0.4 |
| Peak GPU memory (MiB) | 2,016 ± 9 | 2,010 ± 0 |
| GPU-hours per run | 0.067 ± 0.013 | 0.091 ± 0.002 |
| CPU time per run (s) | 247 ± 45 | 351 ± 7 |

### walker, reward level 1

| Quantity | plain FPO++ | labels |
|---|---|---|
| Seeds | 10 | 3 |
| Final return | 967.9 ± 7.8 | 963.9 ± 3.2 |
| Time to convergence (s) | 873 ± 74 | 758 ± 72 |
| Iterations to convergence | 298 ± 13 | 311 ± 22 |
| Simulator steps to convergence | 73,359,360 ± 3,301,793 | 76,394,667 ± 5,292,778 |
| Return on held-out starts | 969.7 ± 5.9 | 962.6 ± 3.4 |
| Return under a push | 962.8 ± 6.1 | 955.8 ± 1.6 |
| Return under changed friction | 954.0 ± 6.9 | 948.6 ± 3.5 |
| Distance from the best | 12.2 ± 7.8 | 16.2 ± 3.2 |
| Peak GPU memory (MiB) | 1,511 ± 3 | 1,537 ± 1 |
| GPU-hours per run | 0.295 ± 0.024 | 0.257 ± 0.026 |
| CPU time per run (s) | 1,083 ± 91 | 951 ± 94 |
