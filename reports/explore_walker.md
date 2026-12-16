# The method with judges that look

Runs finished: 12 of 12. Code: 760497c with changes that were not committed (12 runs).

**What was asked.** Whether the method still ends in the wanted behavior when a judge that looks takes the
place of the simulated one. Each judge is shown strips of frames and told the task and what the person who set it wants in words, and it never sees the
hidden utility. Everything else is the method of the arm `TB-FPO` in the controls: the same reward, settings and
seeds.

**What came out.** How often the method ended in the wanted behavior, inside the band, with each judge, and the plain learners beside:

- walker, reward level 1: claude-opus-5-5 in 0 of 4 runs, PPO has no run yet, FPO++ has no run yet.
  - claude-opus-5-5. 
- walker, reward level 2: claude-opus-5-5 in 0 of 4 runs, PPO has no run yet, FPO++ has no run yet.
  - claude-opus-5-5. 
- walker, reward level 3: claude-opus-5-5 in 1 of 4 runs, PPO has no run yet, FPO++ has no run yet.
  - claude-opus-5-5. 

How often a verdict named the better of two behaviors: claude-opus-5-5 31% (15 of 48), 20% to 45%.

**What this does not show.** Which judge is better in general. Each judge was asked only about the pairs
that its own runs made, and with five seeds 5 of 5 can be told from 0 of 5 and hardly anything else. A verdict counts as
right if it names the behavior with the higher hidden utility, which configs/explore_rounds.yaml defines and no judge is told. A
judge can only choose by what the strips show. Claude through its CLI has no seed and no temperature, so its runs
cannot be repeated exactly. The archive in each run's folder (`judge/`) is the record of every question and reply.

## How to read the numbers

PrefRate is the share of finished runs whose final policy is the wanted behavior (a hidden utility of at
least 0.5) and earns at most epsilon less than the best known return. That is the top return of the census, or
that of the run's own favorites if one earned more. Its interval is Wilson's. All other numbers are medians over seeds,
with an interval for the median in brackets. Both intervals are 95%. With fewer than 6 runs there is none for a median.
`Never` means that a run did not get there, which counts as slower than any number.

## The method with each judge

| Task | Judge | PrefRate | Energy per distance (J/m) | Recovers from a push | Return, changed friction | Return, payload | Return shortfall | Judge's calls | Switches | Rounds | Million steps | Stopped as confident | Wanted one was once the favorite | Rounds until the wanted one |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| walker, reward level 1 | claude-opus-5-5 | 0% (0 of 4), 0% to 49% | 1051 (too few runs) | 0.95 (too few runs) | 977.1 (too few runs) | 978.4 (too few runs) | 0.11 (too few runs) | 72 (too few runs) | 4 (too few runs) | 30 (too few runs) | 639 (too few runs) | 0 of 4 | 0 of 4 | never (too few runs) |
| walker, reward level 1 | PPO | no run yet, 20 missing | - | - | - | - | - | - | - | - | - | - | - | - |
| walker, reward level 1 | FPO++ | no run yet, 10 missing | - | - | - | - | - | - | - | - | - | - | - | - |

| Task | Judge | PrefRate | Energy per distance (J/m) | Recovers from a push | Return, changed friction | Return, payload | Return shortfall | Judge's calls | Switches | Rounds | Million steps | Stopped as confident | Wanted one was once the favorite | Rounds until the wanted one |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| walker, reward level 2 | claude-opus-5-5 | 0% (0 of 4), 0% to 49% | 976 (too few runs) | 0.95 (too few runs) | 961.2 (too few runs) | 959.5 (too few runs) | 0.43 (too few runs) | 72 (too few runs) | 4 (too few runs) | 30 (too few runs) | 638 (too few runs) | 0 of 4 | 0 of 4 | never (too few runs) |
| walker, reward level 2 | PPO | no run yet, 20 missing | - | - | - | - | - | - | - | - | - | - | - | - |
| walker, reward level 2 | FPO++ | no run yet, 10 missing | - | - | - | - | - | - | - | - | - | - | - | - |

| Task | Judge | PrefRate | Energy per distance (J/m) | Recovers from a push | Return, changed friction | Return, payload | Return shortfall | Judge's calls | Switches | Rounds | Million steps | Stopped as confident | Wanted one was once the favorite | Rounds until the wanted one |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| walker, reward level 3 | claude-opus-5-5 | 25% (1 of 4), 5% to 70% | 666 (too few runs) | 0.94 (too few runs) | 965.6 (too few runs) | 959.1 (too few runs) | -0.25 (too few runs) | 70 (too few runs) | 5 (too few runs) | 32 (too few runs) | 644 (too few runs) | 0 of 4 | 1 of 4 | never (too few runs) |
| walker, reward level 3 | PPO | no run yet, 20 missing | - | - | - | - | - | - | - | - | - | - | - | - |
| walker, reward level 3 | FPO++ | no run yet, 10 missing | - | - | - | - | - | - | - | - | - | - | - | - |

## How right each judge was

Each verdict is M answers about one pair, as in the controls. A grade is on the right side if it and the hidden utility of the favorite it graded are both at least y_stop or both below it, as that decides when a run may stop. The simulated judge's grades are the hidden utility itself. A judge that looks also sees whether the task is done, which the hidden utility does not measure, so early in a run, before the labels get there, its low grades count as wrong.

| Task | Judge | Verdicts | Named the better one | Draws | One answer alone | Return alone | Equally good | Grades on the right side of y_stop |
|---|---|---|---|---|---|---|---|---|
| walker, reward level 1 | claude-opus-5-5 | 0 | - | 0 | - | - | 50 | 100% (99 of 99), 96% to 100% |
| walker, reward level 2 | claude-opus-5-5 | 0 | - | 0 | - | - | 52 | 100% (99 of 99), 96% to 100% |
| walker, reward level 3 | claude-opus-5-5 | 48 | 31% (15 of 48), 20% to 45% | 6 | 37% (71 of 192), 30% to 44% | 54% (26 of 48), 40% to 67% | 3 | 86% (67 of 78), 76% to 92% |

The same verdicts, `Named the better one`, by the distance between the two behaviors.

| Task | Judge | 1 to 2 delta | 2 to 4 delta | 4 delta or more |
|---|---|---|---|---|
| walker, reward level 1 | claude-opus-5-5 | - | - | - |
| walker, reward level 2 | claude-opus-5-5 | - | - | - |
| walker, reward level 3 | claude-opus-5-5 | 31% (13 of 42), 19% to 46% | 40% (2 of 5), 12% to 77% | 0% (0 of 1), 0% to 79% |

## What each judge cost

The cost is what the CLI or Ollama reported for every call in the archives, including calls whose reply could
not be read and calls that failed. Claude's cost is at API prices. On the owner's subscription it counts against the
account's limits instead. A local model costs GPU time and memory beside the run. A minute of a run includes training,
measuring, drawing the strips and waiting for the judge.

| Judge | Runs | Calls | Replies that could not be read | Calls that failed | Seconds per call, median (least to most) | Tokens per call, in / out | Cost as reported | Cost per finished run, median | GPU memory of the model, MiB | Minutes per finished run, median | Seconds per round, median | Model that answered |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-opus-5-5 | 12 | 894 | 0 of 894 | 6 | 3.6 (1.5 to 403.6) | 2,481 / 222 | $14.85 | $1.19 | - | 127.0 | 248 | claude-opus-5-5, claude 2.1.346 |

## Runs that are missing or do not count

Every run that the tables above leave out or count as a failure. A share of finished runs can be too good if
the ones that did not finish are the bad ones.

| Task | Never started | Not finished | Ended below the band | Hidden utility not known |
|---|---|---|---|---|
| walker, reward level 1 | PPO (all 20); FPO++ (all 10) | - | - | - |
| walker, reward level 2 | PPO (all 20); FPO++ (all 10) | - | - | - |
| walker, reward level 3 | PPO (all 20); FPO++ (all 10) | - | - | - |

## Benchmark

Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per round, so convergence is seen a round late at most. Steps and time include all measurements. A run that was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest final return in this table.

### walker, reward level 1

| Quantity | claude-opus-5-5 |
|---|---|
| Seeds | 4 |
| Final return | 981.7 ± 0.9 |
| Time to convergence (s) | 3,208 ± 265 |
| Iterations to convergence | 1,047 ± 69 |
| Simulator steps to convergence | 257,341,600 ± 16,849,924 |
| Return on held-out starts | 981.7 ± 1.2 |
| Return under a push | 978.9 ± 1.5 |
| Return under changed friction | 977.0 ± 3.1 |
| Distance from the best | 1.2 ± 0.9 |
| Peak GPU memory (MiB) | 2,960 ± 20 |
| GPU-hours per run | 2.093 ± 0.097 |
| CPU time per run (s) | not measured |

### walker, reward level 2

| Quantity | claude-opus-5-5 |
|---|---|
| Seeds | 4 |
| Final return | 965.1 ± 2.6 |
| Time to convergence (s) | 3,140 ± 218 |
| Iterations to convergence | 1,025 ± 84 |
| Simulator steps to convergence | 251,882,400 ± 20,663,689 |
| Return on held-out starts | 963.6 ± 6.0 |
| Return under a push | 962.2 ± 4.3 |
| Return under changed friction | 960.6 ± 5.6 |
| Distance from the best | 2.7 ± 2.6 |
| Peak GPU memory (MiB) | 2,948 ± 31 |
| GPU-hours per run | 1.974 ± 0.303 |
| CPU time per run (s) | not measured |

### walker, reward level 3

| Quantity | claude-opus-5-5 |
|---|---|
| Seeds | 4 |
| Final return | 968.7 ± 3.5 |
| Time to convergence (s) | 5,193 ± 673 |
| Iterations to convergence | 1,684 ± 193 |
| Simulator steps to convergence | 413,857,600 ± 47,532,817 |
| Return on held-out starts | 969.5 ± 0.9 |
| Return under a push | 966.2 ± 1.5 |
| Return under changed friction | 962.6 ± 4.5 |
| Distance from the best | 3.2 ± 3.5 |
| Peak GPU memory (MiB) | 2,327 ± 1,288 |
| GPU-hours per run | 2.217 ± 0.133 |
| CPU time per run (s) | not measured |
