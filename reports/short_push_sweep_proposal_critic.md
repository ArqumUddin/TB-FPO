# Setting the push

Runs finished: 18 of 18. Code: 359f130 with changes that were not committed (3 runs), 23a7473 with changes that were not committed (15 runs).

**What was expected.** With the present values no challenger leaves the favorite's place, as on the
toys. With a stronger push or longer exploring some do, and after settling they are back within epsilon of the best
return, as another behavior. The favorite stays where it is. If no setting does that, the push itself is at fault and
not its numbers.

**What came out.** With the present values a challenger was away from the favorite when exploring ended in 2 of 3 runs on point_mass. **`present` is taken.** The present values stay in configs/short_rounds_proposal_critic.yaml. Also passed: `I_e = I_s = 0.1`.

All of these are numbers of the method, and no reward is touched (rule 5 of AGENT_INSTRUCTIONS.md). The
push is paid by the trainer, outside of the task, and every return here is the task's alone.

**What was not swept.** delta and epsilon, which the census fixed before any policy was compared.
rho_min and n_0, which matter once the search closes in, and that takes a judge. Only the full plan sweeps them, in
configs/controls.yaml. The bandwidth, which is half the radius, and the window of a gait. I_final and the simulation
budget, as nothing is pushed in the closing stage. K, the shares, recycling and all settings of the learner. Other
combinations, other tasks and levels, and a setting on a task whose table below has no row for it.

**What this does not show.** Whether any of the behaviors is a good one, as nobody was asked. Nor that
the push is worth having, which is what configs/push.yaml is for. Labels can also end up apart by chance, and the row
`no push` shows how often they do. The best of many settings on 3 seeds each looks better than it is, so the one
that is chosen is tried again there, on other seeds.

## What every setting did

Only the last 50% of a run's rounds count, as the labels still learn the task before that. All
seeds of a setting are taken together.

- `Away when exploring ended`: how many challengers were at least delta from the favorite then, of all whose place is
  known. `How far` is the median over all of them and the farthest, in units of delta.
- `Back in the band`: how many of those that were away ended the round within epsilon of the best return, with a
  single behavior that is still at least delta from the favorite's.
- `Rounds with one`: the rounds in which at least one challenger did both. The rule goes by these.
- `Behaviors held` and `Vendi score` are means over the rounds, and count what every report counts.
- `Given up while exploring`: how far challengers were below the best return of any favorite when exploring ended, as
  a median, in epsilon and as a share of the allowance e_max. Without the push it is what they lack for other reasons.
- `The favorite left its place`: the rounds that it ended at least delta from where it was one round before.

### point_mass

| Setting | Away when exploring ended | How far | Runs in which one was | Back in the band | Rounds with one | Behaviors held | Vendi score | Given up while exploring | The favorite left its place | Passes |
|---|---|---|---|---|---|---|---|---|---|---|
| present | 51 of 90 | 2.18, at most 2.33 | 2 of 3 | 44 of 51 | 19 of 30 | 1.63 | 1.73 | 0.5 epsilon (5%) | 0 of 30 | **yes** |
| no push | 21 of 90 | 0.03, at most 2.24 | 1 of 3 | 20 of 21 | 10 of 30 | 1.33 | 1.32 | 0.1 epsilon (1%) | 0 of 30 | - |
| rho_max = 3.33 | 14 of 90 | 0.12, at most 2.25 | 2 of 3 | 12 of 14 | 12 of 30 | 1.40 | 1.39 | 0.1 epsilon (1%) | 0 of 30 | no |
| e_max = 20 | 82 of 90 | 2.47, at most 4.03 | 3 of 3 | 16 of 82 | 6 of 30 | 1.20 | 1.24 | 8.2 epsilon (41%) | 0 of 30 | no |
| I_e = 0.1 | 37 of 54 | 1.36, at most 3.86 | 3 of 3 | 0 of 37 | 0 of 18 | 1.00 | 1.00 | 4.9 epsilon (49%) | 0 of 18 | no |
| I_e = I_s = 0.1 | 24 of 45 | 1.49, at most 2.30 | 3 of 3 | 18 of 24 | 9 of 15 | 1.60 | 1.62 | 0.6 epsilon (6%) | 1 of 15 | **yes** |

## Benchmark

Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per round, so convergence is seen a round late at most. Steps and time include all measurements. A run that was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest final return in this table.

### point_mass

| Quantity | plain FPO++ | present | no push | rho_max = 3.33 | e_max = 20 | I_e = 0.1 | I_e = I_s = 0.1 |
|---|---|---|---|---|---|---|---|
| Seeds | 10 | 3 | 3 | 3 | 3 | 3 | 3 |
| Final return | 84.5 ± 0.3 | 86.0 ± 0.1 | 86.4 ± 0.1 | 86.1 ± 0.1 | 84.9 ± 0.3 | 86.1 ± 0.2 | 85.9 ± 0.0 |
| Time to convergence (s) | 208 ± 41 | 423 ± 26 | 337 ± 21 | 419 ± 36 | 528 ± 54 | 353 ± 2 | 400 ± 57 |
| Iterations to convergence | 103 ± 0 | 166 ± 7 | 129 ± 7 | 162 ± 14 | 198 ± 19 | 145 ± 0 | 169 ± 24 |
| Simulator steps to convergence | 25,313,280 ± 0 | 40,741,973 ± 1,721,150 | 31,798,613 ± 1,721,150 | 39,748,267 ± 3,442,301 | 48,691,627 ± 4,553,736 | 35,645,440 ± 0 | 41,511,680 ± 5,930,240 |
| Return on held-out starts | 84.4 ± 0.3 | 85.9 ± 0.1 | 86.2 ± 0.2 | 85.9 ± 0.3 | 84.8 ± 0.3 | 86.0 ± 0.1 | 85.9 ± 0.1 |
| Return under a push | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| Return under changed friction | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| Distance from the best | 2.0 ± 0.3 | 0.4 ± 0.1 | 0.1 ± 0.1 | 0.4 ± 0.1 | 1.6 ± 0.3 | 0.4 ± 0.2 | 0.6 ± 0.0 |
| Peak GPU memory (MiB) | 2,016 ± 9 | 2,010 ± 0 | 2,010 ± 0 | 2,010 ± 0 | 2,010 ± 0 | 2,010 ± 0 | 2,010 ± 0 |
| GPU-hours per run | 0.067 ± 0.013 | 0.172 ± 0.003 | 0.175 ± 0.006 | 0.174 ± 0.002 | 0.179 ± 0.006 | 0.161 ± 0.001 | 0.159 ± 0.002 |
| CPU time per run (s) | 247 ± 45 | 637 ± 12 | 648 ± 23 | 644 ± 6 | 663 ± 23 | 598 ± 5 | 593 ± 8 |

## The choice

This rule was fixed in configs/push_sweep.yaml before any run. It is the same for every task, and it knows
neither a judge nor the hidden utility. A setting passes if two things are so on every task:

1. In at least 50% of the rounds a challenger was away when exploring ended and back in the band at the end.
2. The favorite left its place in at most 10 percentage points more of the rounds than without the push.

Of those that pass, the one whose labels hold the most behaviors is taken, by its worst task. Up to 0.1 fewer
count as as many, and then the one that gave up the least return while exploring is taken, in units of epsilon. Only a
setting that was run on every task can be taken, as one has to do for all of them.

The push: **`present` is taken.** The present values stay in configs/short_rounds_proposal_critic.yaml. Also passed: `I_e = I_s = 0.1`.

The noise schedule, a control: Not swept in this study.
