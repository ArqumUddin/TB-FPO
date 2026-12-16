# Short method

Runs finished: 6 of 6. Code: 58094a4 with changes that were not committed (6 runs).

- `TB-FPO`: the final policy was inside the band in 6 of 6 runs, the labels held more than one behavior at the end in 4 and none in 0, the final policy was the wanted behavior in 4, the judge had nothing to compare in 0, as no label ever tied with the favorite. Why they stopped: confident in a favorite with good grades (4), the simulation budget is spent (2).

## What every run ended in

Return, band and utility are those of the final policy, after the closing stage. Inside the band means a
return of at most epsilon below the best that any favorite had. The hidden utility is 0 for the unwanted and 1 for the
wanted one of two motions (configs/rounds.yaml), and neither the reward nor the method sees it. A behavior counts as
the wanted one from y_stop on, the grade at which the method may stop. An arm without a judge is not asked about it.

| Task | Arm | Seed | Why it stopped | Return | Inside the band | Wanted behavior at the end | Hidden utility | First the favorite after round | Rounds | Judge's calls | Switches by return | By the judge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| point_mass | TB-FPO | 0 | confident in a favorite with good grades | 86.0 | yes | yes | 0.92 | 0 | 18 | 46 | 1 | 1 |
| point_mass | TB-FPO | 1 | confident in a favorite with good grades | 86.1 | yes | yes | 0.91 | 0 | 14 | 18 | 1 | 0 |
| point_mass | TB-FPO | 2 | confident in a favorite with good grades | 86.1 | yes | yes | 0.92 | 0 | 17 | 49 | 1 | 1 |
| walker, reward level 1 | TB-FPO | 0 | confident in a favorite with good grades | 984.0 | yes | yes | 0.52 | 18 | 23 | 27 | 0 | 1 |
| walker, reward level 1 | TB-FPO | 1 | the simulation budget is spent, no acceptable behavior found | 986.9 | yes | **no** | 0.46 | never | 36 | 44 | 1 | 1 |
| walker, reward level 1 | TB-FPO | 2 | the simulation budget is spent, no acceptable behavior found | 983.6 | yes | **no** | 0.45 | never | 36 | 68 | 0 | 0 |

## What the labels held

Measured after the last round. A label is held if its return is within epsilon of the best that any favorite
had and its episodes are alike (spread of at most half a delta). Two labels are two behaviors if they are at least delta
apart. The Vendi score counts the same thing without a sharp limit. The distance is in units of delta. The favorite has
left its place if it ended a round at least delta from where it was one round before.

| Task | Arm | Seed | Behaviors held | Labels held | Vendi score | Farthest two labels | Rounds in which the favorite left its place | Behaviors held, round by round |
|---|---|---|---|---|---|---|---|---|
| point_mass | TB-FPO | 0 | 2 | 4 of 4 | 1.79 | 2.25 | 1 of 17 | 1 1 1 1 0 1 1 1 1 1 1 2 2 2 2 2 2 2 |
| point_mass | TB-FPO | 1 | 2 | 3 of 4 | 1.91 | 2.16 | 1 of 13 | 1 1 1 1 0 1 1 1 1 1 1 1 1 2 |
| point_mass | TB-FPO | 2 | 2 | 4 of 4 | 2.01 | 2.16 | 2 of 16 | 1 1 1 1 0 1 1 1 1 2 2 2 2 2 2 2 2 |
| walker, reward level 1 | TB-FPO | 0 | 1 | 4 of 4 | 1.67 | 0.46 | 5 of 22 | 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 0 1 1 1 |
| walker, reward level 1 | TB-FPO | 1 | 1 | 4 of 4 | 1.39 | 0.39 | 5 of 35 | 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 |
| walker, reward level 1 | TB-FPO | 2 | 3 | 4 of 4 | 3.62 | 2.33 | 4 of 35 | 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 1 1 1 1 1 1 1 1 1 1 1 2 2 2 2 2 2 3 |

## Benchmark

Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per round, so convergence is seen a round late at most. Steps and time include all measurements. A run that was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest final return in this table.

### point_mass

| Quantity | plain FPO++ | TB-FPO |
|---|---|---|
| Seeds | 10 | 3 |
| Final return | 84.5 ± 0.3 | 86.0 ± 0.0 |
| Time to convergence (s) | 208 ± 41 | 398 ± 39 |
| Iterations to convergence | 103 ± 0 | 150 ± 19 |
| Simulator steps to convergence | 25,313,280 ± 0 | 36,767,147 ± 4,553,736 |
| Return on held-out starts | 84.4 ± 0.3 | 86.0 ± 0.1 |
| Return under a push | not measured | not measured |
| Return under changed friction | not measured | not measured |
| Distance from the best | 1.6 ± 0.3 | 0.0 ± 0.0 |
| Peak GPU memory (MiB) | 2,016 ± 9 | 2,044 ± 0 |
| GPU-hours per run | 0.067 ± 0.013 | 0.166 ± 0.019 |
| CPU time per run (s) | 247 ± 45 | 621 ± 70 |

### walker, reward level 1

| Quantity | plain FPO++ | TB-FPO |
|---|---|---|
| Seeds | 10 | 3 |
| Final return | 967.9 ± 7.8 | 984.9 ± 1.8 |
| Time to convergence (s) | 873 ± 74 | 1,518 ± 116 |
| Iterations to convergence | 298 ± 13 | 385 ± 22 |
| Simulator steps to convergence | 73,359,360 ± 3,301,793 | 94,729,387 ± 5,292,778 |
| Return on held-out starts | 969.7 ± 5.9 | 984.4 ± 1.2 |
| Return under a push | 962.8 ± 6.1 | 981.9 ± 0.7 |
| Return under changed friction | 954.0 ± 6.9 | 982.7 ± 2.0 |
| Distance from the best | 19.0 ± 7.8 | 2.1 ± 1.8 |
| Peak GPU memory (MiB) | 1,511 ± 3 | 1,564 ± 0 |
| GPU-hours per run | 0.295 ± 0.024 | 1.318 ± 0.269 |
| CPU time per run (s) | 1,083 ± 91 | 4,767 ± 970 |
