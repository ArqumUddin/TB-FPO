# The full method with the simulated judge, and its controls

Runs finished: 30 of 30. Code: 58094a4 with changes that were not committed (1 run), 7daef9d with changes that were not committed (3 runs), d811dac with changes that were not committed (22 runs), a348068 with changes that were not committed (4 runs).

Finished runs that ended below the band: 0. The last section but one names every run that does not count.

**What was expected.** On every level the method ends in the wanted behavior more often than the plain
learners, whose seed decides.

**What came out.** How often each learner ended in the wanted behavior, inside the band:

- point_mass: TB-FPO in 5 of 5 runs, PPO in 7 of 20 runs, FPO++ in 7 of 10 runs. TB-FPO against PPO: cannot be told, as the intervals overlap. TB-FPO against FPO++: cannot be told, as the intervals overlap.
- walker, reward level 1: TB-FPO in 2 of 5 runs, PPO in 0 of 20 runs, FPO++ in 0 of 10 runs. TB-FPO against PPO: cannot be told, as the intervals overlap. TB-FPO against FPO++: cannot be told, as the intervals overlap.

The four claims:

- Repulsion: On point_mass; walker, reward level 1 it cannot be told (the intervals overlap).
- Selection: On point_mass it held. On walker, reward level 1 it cannot be told (the intervals overlap).
- Direction: It cannot be told, as no control for it is planned.
- Commitment: It cannot be told, as no control for it is planned.

**What this does not show.** How a real judge would do. This one knows the hidden utility, gives the
right answer 85% of the time, and errs at random. A real one errs more on some pairs than on others, and in
the same way each time it is asked. Nor does it show that two things are equal: where the intervals overlap, a
difference may be too small for this many seeds. There are many comparisons here, so now and then one comes out by
chance. The wanted behavior is the one that configs/short_rounds.yaml says, and the numbers of the push there come from a
sweep of a few runs at most, so a failure may come from them and not from the idea. The four claims are tested
only on the tasks that have controls. The method has a flow policy and PPO a Gaussian one, so a lead over PPO can come
from either. Only the plain FPO++ tells what the method adds.

## How to read the numbers

PrefRate is the share of finished runs whose final policy is the wanted behavior (a hidden utility of at
least 0.5) and earns at most epsilon less than the best known return. That is the top return of the census, or
that of the run's own favorites if one earned more. Its interval is Wilson's. All other numbers are medians over seeds,
with an interval for the median in brackets. Both intervals are 95%. With fewer than 6 runs there is none for a median.
`Never` means that a run did not get there, which counts as slower than any number.

## The reward ladder

Rounds, steps and judge's calls are those until the wanted behavior first became the favorite. A plain
learner has no favorite and is only looked at when it is done. The quality measures are in no reward, with one
exception: levels 2 and 3 of the quadruped pay for energy. Changed friction and payload are one measure with two numbers.
The number of reward terms says little on the walker, where level 3 has as many as level 2, but two of them ask for an
upright torso. No coefficient was tuned here.

### point_mass

| Level | Learner | Reward terms | PrefRate | Routes | Closest to the fragile item (m) | Solved | Wanted one was once the favorite | Rounds until the wanted one | Million steps until then | Judge's calls until then |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | PPO | 1 | 35% (7 of 20), 18% to 57% | right 11, left 8, none 1 | 0.02 (0.01 to 0.50) | 1.00 (1.00 to 1.00) | - | - | - | - |
| standard | FPO++ | 1 | 70% (7 of 10), 40% to 89% | left 7, right 3 | 0.52 (-0.03 to 0.53) | 1.00 (1.00 to 1.00) | - | - | - | - |
| standard | TB-FPO | 1 | 100% (5 of 5), 57% to 100% | left 5 | 0.53 (too few runs) | 1.00 (too few runs) | 5 of 5 | 1 (too few runs) | 2.98 (too few runs) | 1 (too few runs) |

### walker

| Level | Learner | Reward terms | PrefRate | Energy per distance (J/m) | Recovers from a push | Return, changed friction | Return, payload | Wanted one was once the favorite | Rounds until the wanted one | Million steps until then | Judge's calls until then |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PPO | 1 | 0% (0 of 20), 0% to 16% | 556 (511 to 579) | 1.00 (1.00 to 1.00) | 980.7 (978.8 to 981.9) | 978.6 (977.2 to 980.1) | - | - | - | - |
| 1 | FPO++ | 1 | 0% (0 of 10), 0% to 28% | 1034 (931 to 1291) | 0.85 (0.81 to 0.95) | 954.4 (949.5 to 961.8) | 948.4 (942.8 to 956.5) | - | - | - | - |
| 1 | TB-FPO | 1 | 40% (2 of 5), 12% to 77% | 1039 (too few runs) | 0.97 (too few runs) | 984.5 (too few runs) | 983.8 (too few runs) | 2 of 5 | never (too few runs) | never (too few runs) | never (too few runs) |

## The controls

Every arm changes one thing about the method, and has a row also if it has not been run. Tasks on
which no control is planned are not here. The shortfall is how far the final return is below the census's top return,
in units of epsilon, so more than 1 is below the band. A run that did not stop as confident had spent its budget, or
chose last. Both radii are means over a run's rounds, in units of delta.

### point_mass

| Arm | PrefRate | Return shortfall | Judge's calls | Switches | Million steps | Stopped as confident | Scheduled radius | Realized radius |
|---|---|---|---|---|---|---|---|---|
| TB-FPO | 100% (5 of 5), 57% to 100% | -0.52 (too few runs) | 49 (too few runs) | 2 (too few runs) | 55.3 (too few runs) | 5 of 5 | 2.24 (too few runs) | 1.81 (too few runs) |
| no push | 60% (3 of 5), 23% to 88% | -0.62 (too few runs) | 14 (too few runs) | 1 (too few runs) | 49.4 (too few runs) | 3 of 5 | 2.19 (too few runs) | 0.22 (too few runs) |
| coin | 60% (3 of 5), 23% to 88% | -0.61 (too few runs) | 141 (too few runs) | 10 (too few runs) | 110 (too few runs) | 2 of 5 | 2.51 (too few runs) | 1.95 (too few runs) |

### walker, reward level 1

| Arm | PrefRate | Return shortfall | Judge's calls | Switches | Million steps | Stopped as confident | Scheduled radius | Realized radius |
|---|---|---|---|---|---|---|---|---|
| TB-FPO | 40% (2 of 5), 12% to 77% | 0.02 (too few runs) | 40 (too few runs) | 1 (too few runs) | 330 (too few runs) | 2 of 5 | 2.58 (too few runs) | 0.60 (too few runs) |
| no push | 0% (0 of 5), 0% to 43% | 0.01 (too few runs) | 36 (too few runs) | 1 (too few runs) | 330 (too few runs) | 0 of 5 | 2.56 (too few runs) | 0.30 (too few runs) |
| coin | 40% (2 of 5), 12% to 77% | 0.01 (too few runs) | 68 (too few runs) | 1 (too few runs) | 330 (too few runs) | 2 of 5 | 2.59 (too few runs) | 0.63 (too few runs) |

## How right the judge has to be

PrefRate by how often a single answer of the judge is right. p = 0.5 is a coin and p = 1 an oracle.
The last column compares the lowest with the highest p that every arm here has.

| Task | Arm | p = 0.85 | p = 0.5 | At p = 0.5 against 0.85 |
|---|---|---|---|---|
| point_mass | TB-FPO | 100% (5 of 5), 57% to 100% | 60% (3 of 5), 23% to 88% | cannot be told |
| walker, reward level 1 | TB-FPO | 40% (2 of 5), 12% to 77% | 40% (2 of 5), 12% to 77% | cannot be told |

## The schedule of the radius

This study does not sweep the radius.

## When nothing is acceptable

This study has no version of a task in which nothing is acceptable.

## The four claims

### Repulsion

**On point_mass; walker, reward level 1 it cannot be told (the intervals overlap).**

With the push, the labels hold more distinct behaviors inside the tie band than without
it, and challengers pay less for that than the allowance beta (K - 1). It holds if both are so. `Behaviors held` is the
mean over a run's rounds. `Given up while exploring` is how far challengers were below the best return of any favorite
when exploring ended, as a share of the allowance, so 1 is all that they may pay. Without the push it shows what they
lack for other reasons, since a label that has not learned the task yet earns less too. `no gate` has the push and
nothing that guards the return.

| Task | Arm | Behaviors held | Vendi score | Given up while exploring | Return shortfall |
|---|---|---|---|---|---|
| point_mass | TB-FPO | 1.39 (too few runs) | 1.48 (too few runs) | 0.09 (too few runs) | -0.52 (too few runs) |
| point_mass | no push | 0.93 (too few runs) | 1.00 (too few runs) | 0.05 (too few runs) | -0.62 (too few runs) |
| walker, reward level 1 | TB-FPO | 0.64 (too few runs) | 1.04 (too few runs) | 0.01 (too few runs) | 0.02 (too few runs) |
| walker, reward level 1 | no push | 0.64 (too few runs) | 0.86 (too few runs) | 0.01 (too few runs) | 0.01 (too few runs) |

### Selection

**On point_mass it held. On walker, reward level 1 it cannot be told (the intervals overlap).**

The judge names the behavior that is better on what the reward never measured. It holds
if more of its verdicts are right than those of a coin, and more than if the higher return had been taken on the same
pairs. `One answer alone` is how often a single answer is right, which is the same with M = 1 in place of M = 4. A draw
names nobody and keeps the favorite, so it is not counted as right. Pairs that are equally good have no better one and
are only counted. The intervals take verdicts as independent, although those of one run are not quite.

| Task | Arm | Verdicts | Named the better one | Draws | One answer alone | Return alone | Equally good | PrefRate |
|---|---|---|---|---|---|---|---|---|
| point_mass | TB-FPO | 32 | 84% (27 of 32), 68% to 93% | 5 | 81% (104 of 128), 74% to 87% | 19% (6 of 32), 9% to 35% | 0 | 100% (5 of 5), 57% to 100% |
| point_mass | coin | 112 | 29% (32 of 112), 21% to 38% | 43 | 48% (214 of 448), 43% to 52% | 29% (33 of 112), 22% to 38% | 0 | 60% (3 of 5), 23% to 88% |
| walker, reward level 1 | TB-FPO | 15 | 87% (13 of 15), 62% to 96% | 2 | 87% (52 of 60), 76% to 93% | 60% (9 of 15), 36% to 80% | 0 | 40% (2 of 5), 12% to 77% |
| walker, reward level 1 | coin | 33 | 24% (8 of 33), 13% to 41% | 13 | 48% (63 of 132), 39% to 56% | 45% (15 of 33), 30% to 62% | 0 | 40% (2 of 5), 12% to 77% |

The same verdicts of the method on all tasks together, by the distance between the two behaviors. This cannot show that the judge is more reliable on pairs that are far apart, as the simulated one is wrong equally often at every distance. It shows which pairs the search made.

| Distance | Verdicts | Named the better one | Draws | One answer alone | Return alone |
|---|---|---|---|---|---|
| 1 to 2 delta | 17 | 82% (14 of 17), 59% to 94% | 3 | 85% (58 of 68), 75% to 92% | 59% (10 of 17), 36% to 78% |
| 2 to 4 delta | 30 | 87% (26 of 30), 70% to 95% | 4 | 82% (98 of 120), 74% to 88% | 17% (5 of 30), 7% to 34% |
| 4 delta or more | 0 | - | 0 | - | - |

### Direction

**It cannot be told, as no control for it is planned.**

### Commitment

**It cannot be told, as no control for it is planned.**

## The search, round by round

The method's finished runs at every round: the median, and the lowest to the highest in brackets. `Runs` is
how many were still training. Radii are in units of delta. The realized radius is the distance from the favorite to the
farthest label at the end of a round, and `After exploring` is the same before everybody settled. The scheduled radius,
accuracy, directedness, cosine, confidence and share are what a round ran with, so they come from the rounds before it.
The accuracy is how often the direction model names the winner of one verdict when it is fitted to all the others, and
0.50 is a guess.

### point_mass

| Round | Runs | Scheduled radius | After exploring | Realized radius | Accuracy of the direction model | Directedness | Cosine with the true direction | Confidence | Favorite's share | Behaviors held |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 5 | 3.33 (3.33 to 3.33) | 0.39 (0.36 to 0.69) | 0.18 (0.17 to 0.26) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.00 (0.00 to 0.00) | 0.25 (0.25 to 0.25) | 1.0 (1.0 to 1.0) |
| 1 | 5 | 2.94 (2.91 to 2.96) | 0.26 (0.23 to 0.39) | 0.21 (0.15 to 0.30) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.20 (0.20 to 0.20) | 0.35 (0.35 to 0.35) | 1.0 (1.0 to 1.0) |
| 2 | 5 | 2.65 (2.62 to 2.69) | 0.21 (0.18 to 0.39) | 0.17 (0.15 to 0.52) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.33 (0.33 to 0.33) | 0.42 (0.42 to 0.42) | 1.0 (1.0 to 1.0) |
| 3 | 5 | 2.43 (2.40 to 2.49) | 0.19 (0.14 to 1.59) | 0.43 (0.15 to 3.01) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.43 (0.43 to 0.43) | 0.46 (0.46 to 0.46) | 1.0 (0.0 to 1.0) |
| 4 | 5 | 2.29 (2.25 to 2.63) | 1.54 (0.18 to 3.90) | 3.27 (0.60 to 3.61) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.50 (0.33 to 0.50) | 0.50 (0.42 to 0.50) | 0.0 (0.0 to 1.0) |
| 5 | 5 | 2.53 (2.17 to 2.80) | 3.36 (2.62 to 4.13) | 2.25 (1.86 to 4.23) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.43 (0.36 to 0.50) | 0.46 (0.43 to 0.50) | 1.0 (1.0 to 2.0) |
| 6 | 5 | 2.47 (2.04 to 2.78) | 1.95 (1.77 to 3.96) | 1.97 (0.94 to 2.73) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.25 (0.25 to 0.25) | 0.46 (0.39 to 0.55) | 0.48 (0.44 to 0.53) | 1.0 (1.0 to 1.0) |
| 7 | 5 | 2.24 (1.94 to 2.92) | 1.96 (0.67 to 2.06) | 1.99 (0.54 to 2.12) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.31 (0.31 to 0.31) | 0.53 (0.47 to 0.60) | 0.51 (0.48 to 0.55) | 1.0 (1.0 to 1.0) |
| 8 | 5 | 2.09 (1.85 to 3.02) | 2.04 (0.48 to 2.15) | 2.06 (0.51 to 2.13) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.33 (0.33 to 0.33) | 0.58 (0.53 to 0.63) | 0.54 (0.52 to 0.57) | 1.0 (1.0 to 2.0) |
| 9 | 5 | 1.98 (1.78 to 3.10) | 2.08 (0.69 to 2.22) | 2.09 (0.59 to 2.16) | 0.75 (0.50 to 1.00) | 0.00 (0.00 to 0.00) | 0.08 (0.08 to 0.08) | 0.62 (0.58 to 0.66) | 0.56 (0.54 to 0.58) | 2.0 (1.0 to 2.0) |
| 10 | 5 | 1.89 (1.72 to 3.14) | 2.11 (1.01 to 2.16) | 2.13 (0.68 to 2.19) | 0.50 (0.50 to 1.00) | 0.00 (0.00 to 0.00) | -0.16 (-0.23 to 0.00) | 0.64 (0.57 to 0.69) | 0.57 (0.54 to 0.60) | 2.0 (1.0 to 2.0) |
| 11 | 5 | 1.81 (1.67 to 2.66) | 2.14 (1.47 to 2.20) | 2.15 (1.12 to 2.21) | 0.75 (0.50 to 1.00) | 0.00 (0.00 to 0.00) | -0.18 (-0.24 to 0.06) | 0.65 (0.59 to 0.71) | 0.58 (0.55 to 0.61) | 2.0 (1.0 to 2.0) |
| 12 | 5 | 1.74 (1.62 to 2.29) | 2.16 (1.20 to 2.23) | 2.17 (1.70 to 2.20) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) | -0.20 (-0.23 to 0.01) | 0.68 (0.63 to 0.73) | 0.59 (0.57 to 0.62) | 2.0 (1.0 to 2.0) |
| 13 | 5 | 1.69 (1.58 to 2.02) | 2.18 (2.07 to 2.22) | 2.18 (2.12 to 2.23) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) | -0.16 (-0.21 to 0.07) | 0.70 (0.66 to 0.75) | 0.60 (0.58 to 0.62) | 2.0 (2.0 to 2.0) |
| 14 | 3 | 1.70 (1.64 to 1.81) | 2.19 (2.19 to 2.19) | 2.18 (2.18 to 2.23) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) | -0.16 (-0.22 to 0.10) | 0.70 (0.69 to 0.72) | 0.60 (0.59 to 0.61) | 2.0 (2.0 to 2.0) |
| 15 | 3 | 1.65 (1.60 to 1.67) | 2.20 (2.16 to 2.22) | 2.20 (2.17 to 2.22) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.80) | -0.12 (-0.20 to 0.06) | 0.72 (0.71 to 0.74) | 0.61 (0.61 to 0.62) | 2.0 (2.0 to 2.0) |
| 16 | 2 | 1.62 (1.61 to 1.63) | 2.18 (2.16 to 2.19) | 2.19 (2.15 to 2.23) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) | -0.16 (-0.24 to -0.09) | 0.73 (0.73 to 0.74) | 0.62 (0.62 to 0.62) | 2.0 (2.0 to 2.0) |
| 17 | 1 | 1.59 (1.59 to 1.59) | 2.22 (2.22 to 2.22) | 2.25 (2.25 to 2.25) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) | -0.17 (-0.17 to -0.17) | 0.75 (0.75 to 0.75) | 0.62 (0.62 to 0.62) | 2.0 (2.0 to 2.0) |

### walker, reward level 1

| Round | Runs | Scheduled radius | After exploring | Realized radius | Accuracy of the direction model | Directedness | Cosine with the true direction | Confidence | Favorite's share | Behaviors held |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 5 | 3.33 (3.33 to 3.33) | 0.84 (0.58 to 1.11) | 0.96 (0.35 to 1.38) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.00 (0.00 to 0.00) | 0.25 (0.25 to 0.25) | 0.0 (0.0 to 0.0) |
| 1 | 5 | 3.33 (3.32 to 3.33) | 0.99 (0.79 to 1.41) | 1.05 (0.57 to 1.21) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.20 (0.20 to 0.20) | 0.35 (0.35 to 0.35) | 0.0 (0.0 to 0.0) |
| 2 | 5 | 3.33 (3.30 to 3.33) | 1.25 (0.62 to 2.17) | 0.69 (0.53 to 2.23) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.33 (0.33 to 0.33) | 0.42 (0.42 to 0.42) | 0.0 (0.0 to 0.0) |
| 3 | 5 | 3.23 (3.19 to 3.25) | 0.72 (0.43 to 1.55) | 0.34 (0.26 to 0.76) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.33 (0.33 to 0.43) | 0.42 (0.41 to 0.46) | 0.0 (0.0 to 0.0) |
| 4 | 5 | 3.13 (3.07 to 3.13) | 0.46 (0.38 to 0.74) | 0.23 (0.19 to 0.61) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.43 (0.42 to 0.50) | 0.46 (0.46 to 0.50) | 0.0 (0.0 to 0.0) |
| 5 | 5 | 3.02 (2.94 to 3.03) | 0.42 (0.23 to 0.75) | 0.28 (0.18 to 0.44) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.50 (0.50 to 0.56) | 0.50 (0.50 to 0.53) | 0.0 (0.0 to 0.0) |
| 6 | 5 | 2.92 (2.83 to 2.93) | 0.51 (0.31 to 0.59) | 0.24 (0.23 to 0.50) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.55 (0.55 to 0.60) | 0.53 (0.53 to 0.55) | 0.0 (0.0 to 0.0) |
| 7 | 5 | 2.83 (2.72 to 2.85) | 0.54 (0.37 to 0.76) | 0.31 (0.16 to 0.70) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.60 (0.60 to 0.64) | 0.55 (0.55 to 0.57) | 0.0 (0.0 to 0.0) |
| 8 | 5 | 2.74 (2.62 to 2.77) | 0.33 (0.27 to 0.38) | 0.24 (0.16 to 0.45) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.64 (0.63 to 0.67) | 0.57 (0.57 to 0.58) | 0.0 (0.0 to 0.0) |
| 9 | 5 | 2.67 (2.54 to 2.70) | 0.30 (0.22 to 0.42) | 0.23 (0.15 to 0.37) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.67 (0.66 to 0.69) | 0.58 (0.58 to 0.60) | 0.0 (0.0 to 0.0) |
| 10 | 5 | 2.62 (2.47 to 2.65) | 0.32 (0.23 to 0.82) | 0.23 (0.15 to 0.26) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.69 (0.69 to 0.71) | 0.60 (0.60 to 0.61) | 0.0 (0.0 to 1.0) |
| 11 | 5 | 2.57 (2.42 to 2.60) | 0.26 (0.17 to 0.66) | 0.31 (0.21 to 0.62) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.71 (0.71 to 0.73) | 0.61 (0.61 to 0.62) | 0.0 (0.0 to 1.0) |
| 12 | 5 | 2.54 (2.38 to 2.56) | 0.53 (0.23 to 0.95) | 0.26 (0.15 to 0.91) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.73 (0.73 to 0.75) | 0.62 (0.62 to 0.62) | 0.0 (0.0 to 1.0) |
| 13 | 5 | 2.51 (2.35 to 2.53) | 0.28 (0.27 to 1.00) | 0.31 (0.17 to 0.93) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.75 (0.75 to 0.76) | 0.62 (0.62 to 0.63) | 0.0 (0.0 to 1.0) |
| 14 | 5 | 2.49 (2.32 to 2.51) | 0.44 (0.27 to 1.05) | 0.32 (0.24 to 1.06) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.76 (0.76 to 0.78) | 0.63 (0.63 to 0.64) | 0.0 (0.0 to 1.0) |
| 15 | 5 | 2.48 (2.30 to 2.49) | 0.42 (0.20 to 0.90) | 0.40 (0.15 to 0.59) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.78 (0.78 to 0.79) | 0.64 (0.64 to 0.64) | 1.0 (0.0 to 1.0) |
| 16 | 5 | 2.47 (2.29 to 2.48) | 0.72 (0.19 to 1.00) | 0.62 (0.09 to 0.94) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.79 (0.79 to 0.80) | 0.64 (0.64 to 0.65) | 1.0 (0.0 to 1.0) |
| 17 | 5 | 2.46 (2.27 to 2.46) | 0.62 (0.34 to 0.93) | 0.58 (0.24 to 1.28) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.80 (0.80 to 0.81) | 0.65 (0.65 to 0.65) | 1.0 (0.0 to 1.0) |
| 18 | 5 | 2.44 (2.26 to 2.46) | 0.56 (0.24 to 1.13) | 0.57 (0.23 to 1.22) | no verdict yet | 0.00 (0.00 to 0.00) | no verdict yet | 0.81 (0.81 to 0.82) | 0.65 (0.65 to 0.66) | 1.0 (0.0 to 1.0) |
| 19 | 5 | 2.42 (2.24 to 2.46) | 0.68 (0.13 to 1.05) | 0.59 (0.17 to 1.00) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | not recorded | 0.82 (0.82 to 0.83) | 0.66 (0.66 to 0.66) | 1.0 (1.0 to 1.0) |
| 20 | 5 | 2.39 (2.23 to 2.46) | 0.70 (0.26 to 1.10) | 0.43 (0.22 to 1.08) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.47 (0.47 to 0.47) | 0.83 (0.81 to 0.83) | 0.66 (0.66 to 0.67) | 1.0 (1.0 to 1.0) |
| 21 | 5 | 2.37 (2.20 to 2.45) | 0.40 (0.29 to 1.03) | 0.37 (0.19 to 0.92) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.39 (0.29 to 0.48) | 0.83 (0.82 to 0.83) | 0.67 (0.66 to 0.67) | 1.0 (1.0 to 1.0) |
| 22 | 5 | 2.36 (2.18 to 2.45) | 0.45 (0.22 to 1.03) | 0.42 (0.17 to 0.71) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.38 (0.29 to 0.48) | 0.84 (0.83 to 0.84) | 0.67 (0.66 to 0.67) | 1.0 (1.0 to 1.0) |
| 23 | 5 | 2.34 (2.17 to 2.46) | 0.45 (0.21 to 0.81) | 0.49 (0.20 to 0.68) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.38 (0.28 to 0.49) | 0.85 (0.83 to 0.85) | 0.67 (0.67 to 0.67) | 1.0 (1.0 to 1.0) |
| 24 | 4 | 2.38 (2.24 to 2.46) | 0.43 (0.33 to 0.49) | 0.42 (0.33 to 0.61) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.48 (0.48 to 0.48) | 0.85 (0.84 to 0.85) | 0.68 (0.67 to 0.68) | 1.0 (1.0 to 1.0) |
| 25 | 4 | 2.38 (2.23 to 2.46) | 0.51 (0.39 to 0.68) | 0.53 (0.47 to 0.61) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.48 (0.48 to 0.48) | 0.86 (0.85 to 0.86) | 0.68 (0.67 to 0.68) | 1.0 (1.0 to 1.0) |
| 26 | 4 | 2.37 (2.21 to 2.46) | 0.61 (0.42 to 0.74) | 0.52 (0.44 to 0.66) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.48 (0.48 to 0.48) | 0.86 (0.85 to 0.86) | 0.68 (0.68 to 0.68) | 1.0 (1.0 to 1.0) |
| 27 | 4 | 2.36 (2.20 to 2.46) | 0.58 (0.44 to 0.84) | 0.58 (0.47 to 0.77) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.47 (0.47 to 0.47) | 0.87 (0.86 to 0.87) | 0.68 (0.68 to 0.68) | 1.0 (1.0 to 1.0) |
| 28 | 4 | 2.35 (2.19 to 2.47) | 0.77 (0.54 to 0.97) | 0.68 (0.50 to 0.83) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.47 (0.47 to 0.47) | 0.87 (0.86 to 0.87) | 0.69 (0.68 to 0.69) | 1.0 (1.0 to 1.0) |
| 29 | 4 | 2.35 (2.18 to 2.47) | 0.75 (0.54 to 1.20) | 0.79 (0.45 to 0.97) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.47 (0.47 to 0.47) | 0.87 (0.87 to 0.87) | 0.69 (0.68 to 0.69) | 1.0 (1.0 to 2.0) |
| 30 | 4 | 2.34 (2.17 to 2.47) | 0.77 (0.55 to 1.26) | 0.85 (0.45 to 1.05) | 0.50 (0.50 to 0.50) | 0.00 (0.00 to 0.00) | 0.47 (0.47 to 0.47) | 0.88 (0.87 to 0.88) | 0.69 (0.69 to 0.69) | 1.5 (1.0 to 2.0) |
| 31 | 3 | 2.39 (2.29 to 2.46) | 1.05 (0.79 to 1.32) | 1.03 (0.80 to 1.17) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) | 0.57 (0.57 to 0.57) | 0.88 (0.88 to 0.88) | 0.69 (0.69 to 0.69) | 2.0 (1.0 to 2.0) |
| 32 | 3 | 2.38 (2.28 to 2.46) | 1.28 (0.62 to 1.43) | 1.18 (0.83 to 1.29) | 0.75 (0.50 to 1.00) | 0.00 (0.00 to 0.00) | 0.75 (0.58 to 0.92) | 0.89 (0.88 to 0.89) | 0.69 (0.69 to 0.69) | 2.0 (1.0 to 2.0) |
| 33 | 3 | 2.37 (2.28 to 2.45) | 1.19 (0.77 to 1.45) | 1.24 (0.87 to 1.30) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) | 0.76 (0.59 to 0.94) | 0.89 (0.88 to 0.89) | 0.69 (0.69 to 0.69) | 2.0 (2.0 to 2.0) |
| 34 | 3 | 2.37 (2.28 to 2.45) | 1.20 (0.96 to 1.43) | 1.32 (1.06 to 1.39) | 1.00 (1.00 to 1.00) | 0.00 (0.00 to 0.00) | 0.77 (0.59 to 0.95) | 0.89 (0.89 to 0.89) | 0.70 (0.69 to 0.70) | 2.0 (2.0 to 2.0) |
| 35 | 3 | 2.35 (2.28 to 2.44) | 1.36 (1.28 to 1.56) | 1.31 (0.90 to 1.64) | 1.00 (0.50 to 1.00) | 0.00 (0.00 to 0.00) | 0.77 (0.59 to 0.95) | 0.89 (0.89 to 0.89) | 0.70 (0.69 to 0.70) | 2.0 (1.0 to 2.0) |

## Runs that are missing or do not count

Every run that the tables above leave out or count as a failure. A share of finished runs can be too good if
the ones that did not finish are the bad ones.

| Task | Never started | Not finished | Ended below the band | Hidden utility not known |
|---|---|---|---|---|
| point_mass | - | - | PPO (seeds 8, 10, 13, 16) | - |

## Benchmark

Values are mean ± standard deviation over seeds. The return is that of the favorite, measured once per round, so convergence is seen a round late at most. Steps and time include all measurements. A run that was interrupted shows the time of the rounds that were kept, and no CPU time. The best is the highest final return in this table.

### point_mass

| Quantity | plain FPO++ | TB-FPO | no push | coin |
|---|---|---|---|---|
| Seeds | 10 | 5 | 5 | 5 |
| Final return | 84.5 ± 0.3 | 86.0 ± 0.1 | 86.4 ± 0.2 | 86.2 ± 0.1 |
| Time to convergence (s) | 208 ± 41 | 398 ± 34 | 377 ± 27 | 434 ± 40 |
| Iterations to convergence | 103 ± 0 | 148 ± 10 | 136 ± 10 | 158 ± 15 |
| Simulator steps to convergence | 25,313,280 ± 0 | 36,369,664 ± 2,494,184 | 33,388,544 ± 2,494,184 | 38,754,560 ± 3,651,111 |
| Return on held-out starts | 84.4 ± 0.3 | 85.9 ± 0.2 | 86.3 ± 0.4 | 86.2 ± 0.1 |
| Return under a push | not measured | not measured | not measured | not measured |
| Return under changed friction | not measured | not measured | not measured | not measured |
| Distance from the best | 2.2 ± 0.3 | 0.7 ± 0.1 | 0.3 ± 0.2 | 0.4 ± 0.1 |
| Peak GPU memory (MiB) | 2,016 ± 9 | 2,044 ± 0 | 2,044 ± 0 | 2,044 ± 0 |
| GPU-hours per run | 0.067 ± 0.013 | 0.162 ± 0.014 | 0.221 ± 0.105 | 0.291 ± 0.063 |
| CPU time per run (s) | 247 ± 45 | 605 ± 52 | 814 ± 373 | 1,078 ± 231 |

### walker, reward level 1

| Quantity | plain FPO++ | TB-FPO | no push | coin |
|---|---|---|---|---|
| Seeds | 10 | 5 | 5 | 5 |
| Final return | 967.9 ± 7.8 | 984.3 ± 1.6 | 984.6 ± 1.0 | 984.0 ± 2.4 |
| Time to convergence (s) | 873 ± 74 | 1,555 ± 224 | 1,629 ± 118 | 1,618 ± 81 |
| Iterations to convergence | 298 ± 13 | 403 ± 49 | 403 ± 31 | 403 ± 17 |
| Simulator steps to convergence | 73,359,360 ± 3,301,793 | 99,007,488 ± 11,952,775 | 99,007,488 ± 7,669,964 | 99,007,488 ± 4,099,768 |
| Return on held-out starts | 969.7 ± 5.9 | 984.4 ± 0.7 | 984.4 ± 0.8 | 983.8 ± 1.3 |
| Return under a push | 962.8 ± 6.1 | 982.9 ± 0.8 | 983.4 ± 0.4 | 982.9 ± 1.7 |
| Return under changed friction | 954.0 ± 6.9 | 983.2 ± 1.4 | 983.5 ± 0.9 | 982.6 ± 1.9 |
| Distance from the best | 19.0 ± 7.8 | 2.6 ± 1.6 | 2.3 ± 1.0 | 2.9 ± 2.4 |
| Peak GPU memory (MiB) | 1,511 ± 3 | 1,564 ± 0 | 1,564 ± 0 | 1,564 ± 0 |
| GPU-hours per run | 0.295 ± 0.024 | 1.370 ± 0.215 | 1.503 ± 0.012 | 1.386 ± 0.293 |
| CPU time per run (s) | 1,083 ± 91 | 4,956 ± 775 | 5,433 ± 44 | 5,016 ± 1,055 |
