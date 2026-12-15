# Short labels proposal critic

Runs finished: 3 of 3. Code: e1b3323 with changes that were not committed (3 runs).

- `labels`: the final policy was inside the band in 3 of 3 runs, the labels held more than one behavior at the end in 0 and none in 0. Why they stopped: the simulation budget is spent (3).

## What every run ended in

Return, band and utility are those of the final policy, after the closing stage. Inside the band means a
return of at most epsilon below the best that any favorite had. The hidden utility is 0 for the unwanted and 1 for the
wanted one of two motions (configs/rounds.yaml), and neither the reward nor the method sees it. A behavior counts as
the wanted one from y_stop on, the grade at which the method may stop. An arm without a judge is not asked about it.

| Task | Arm | Seed | Why it stopped | Return | Inside the band | Wanted behavior at the end | Hidden utility | First the favorite after round | Rounds | Judge's calls | Switches by return | By the judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| point_mass | labels | 0 | the simulation budget is spent | 83.7 | yes | - | - | - | 10 | 0 | 1 | 0 |
| point_mass | labels | 1 | the simulation budget is spent | 84.2 | yes | - | - | - | 10 | 0 | 0 | 0 |
| point_mass | labels | 2 | the simulation budget is spent | 84.3 | yes | - | - | - | 10 | 0 | 1 | 0 |

## What the labels held

Measured after the last round. A label is held if its return is within epsilon of the best that any favorite
had and its episodes are alike (spread of at most half a delta). Two labels are two behaviors if they are at least delta
apart. The Vendi score counts the same thing without a sharp limit. The distance is in units of delta. The favorite has
left its place if it ended a round at least delta from where it was one round before.

| Task | Arm | Seed | Behaviors held | Labels held | Vendi score | Farthest two labels | Rounds in which the favorite left its place | Behaviors held, round by round |
|---|---|---|---|---|---|---|---|---|
| point_mass | labels | 0 | 1 | 3 of 4 | 1.06 | 0.44 | 1 of 9 | 1 1 1 0 0 1 1 1 1 1 |
| point_mass | labels | 1 | 1 | 4 of 4 | 1.01 | 0.04 | 2 of 9 | 1 1 1 1 0 1 1 1 1 1 |
| point_mass | labels | 2 | 1 | 4 of 4 | 1.03 | 0.07 | 1 of 9 | 1 1 1 0 1 1 1 1 1 1 |

## Benchmark

Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per round, so convergence is seen a round late at most. Steps and time include all measurements. A run that was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest final return in this table.

### point_mass

| Quantity | plain FPO++ | labels |
|---|---|---|
| Seeds | 10 | 3 |
| Final return | 84.5 ± 0.3 | 84.1 ± 0.3 |
| Time to convergence (s) | 208 ± 41 | 273 ± 15 |
| Iterations to convergence | 103 ± 0 | 101 ± 7 |
| Simulator steps to convergence | 25,313,280 ± 0 | 24,842,667 ± 1,721,150 |
| Return on held-out starts | 84.4 ± 0.3 | 84.2 ± 0.3 |
| Return under a push | not measured | not measured |
| Return under changed friction | not measured | not measured |
| Distance from the best | 0.4 ± 0.3 | 0.8 ± 0.3 |
| Peak GPU memory (MiB) | 2,016 ± 9 | 2,010 ± 0 |
| GPU-hours per run | 0.067 ± 0.013 | 0.092 ± 0.003 |
| CPU time per run (s) | 247 ± 45 | 350 ± 11 |
