# The census of ties

Do plain learners, without any push, end in different behaviors that earn the same? That is what TB-FPO needs, as it
chooses between such behaviors. **Both tasks have a tie.** The walker is measured on level 1 only.

## What was found

- **Point mass: a clean tie between two routes.** 15 of 30 policies go left of the pillar and earn 84.7, and 14 go right
  and earn 84.6. Every one of them takes the same route in all 64 episodes. Only the left one stays away from the fragile
  spot, by 0.48 m or more. The right one touches it or nearly does. The reward does not say so. FPO++ went left 7 times
  of 10, and PPO 8 times of 20.
- **Walker: many gaits that earn the same.** Policies that have one clear behavior fall into 13 different ones, with
  returns from 975.3 to 984.7, all within 1%. Their torsos are 0.29 to 0.68 m high, and their limps go from 0.07 to 0.67.
  Each learner has a tie on its own too.
- **No walker walks upright.** Upright is a torso height of 1.23 m. The highest of all 30 has 0.68 m. The simulated
  judge will call a behavior acceptable from about 0.72 m, so none that chance found would do. The method has to find
  something that these 30 runs did not.
- **FPO++ walkers use more energy.** 893 to 1,426 J per meter, against 481 to 739 for PPO. They had half the training of
  the full plan's runs.
- **FPO++ is steady on the point mass, PPO is not.** All ten FPO++ runs end between 83.9 and 84.9, and all solve the
  task. Three of PPO's 20 do not solve it. They end at 77.3, 79.4 and 31.7, after being at 86 earlier in training.

## A concern for what comes next

**Most FPO++ walkers have no single behavior.** For 8 of 10, the episodes differ from each other by more than the limit
(a spread of 0.5). The gate never sends such a label to the judge, so on the walker the judge might rarely be asked.

- These 8 are close to the limit, at 0.54 to 0.71. The 8 PPO policies without a single behavior are far from it, at 1.56
  to 4.37.
- Less training seems to be part of it. The five FPO++ walkers of the full plan (`learners.md`) had twice the steps.
  Measured the same way, they have 0.16, 0.32, 0.39, 0.510 and 0.511, so three of five are within the limit,
  against two of ten here.
- The number itself is not exact. Measured a second time, one policy went from 0.66 to 1.30, another from 0.68 to 0.54,
  and the others by up to 0.07. The physics on the GPU does not repeat exactly.
- The limit stays as it is, as it was fixed beforehand. `short_labels` shows how consistent the labels of one
  network are.

## What to keep in mind

- **The seeds are few.** FPO++ has 10 per task and PPO 20. A behavior that one run in ten ends in is missed by ten runs
  about a third of the time.
- **The number of gaits is not exact.** Nearly every walker is a behavior of its own, so more seeds would find more. The
  tie does not depend on the count. It is also there without the entry for which foot leads, and with the first steps
  included.
- **The walker's FPO++ had 90 million steps here and 180 in the full plan.** It ends at 969.8 on average,
  against 981.5 there.
- **Numbers for what comes next.** The top returns are 984.7 on the walker and 84.7 on the point mass. The tie band is 3%
  of that: 29.5 and 2.5.

## The tables

Policies measured: 60 of 60. Each is scored on 64 episodes from the same start states.

A learner has 20 seeds on a task and level, but only 10 for fpopp on walker, only 10 for fpopp on point_mass, to save time. A rare behavior is easier to miss with fewer.

A row is one behavior. Its share is the share of a learner's seeds that ended in it. There is a tie when two behaviors at least delta apart have mean returns within 3% of the best. Delta and that tolerance were fixed beforehand (docs/TASKS.md). Which foot leads was made part of a behavior after walkers that limp had been seen, so each table also says what is found without it. A policy whose episodes differ by too much among themselves has no single behavior.

### point_mass

Tie: **yes**

| Behavior | fpopp | ppo | Mean return | Solved | Routes | Closest to the fragile item (m) |
|---|---|---|---|---|---|---|
| A | 70% (7 of 10) | 40% (8 of 20) | 84.7 | 100% | left 100% | 0.48 |
| B | 30% (3 of 10) | 55% (11 of 20) | 84.6 | 86% | right 100% | -0.06 |
| C | 0% (0 of 10) | 5% (1 of 20) | 31.7 | 0% | none 100% | 0.12 |

### walker, reward level 1

Tie: **yes**

| Behavior | fpopp | ppo | Mean return | Energy per distance (J/m) | Recovers from a push | Return, changed friction | Return, payload | Limp (0 to 1) | Torso height (m) |
|---|---|---|---|---|---|---|---|---|---|
| A | 0% (0 of 10) | 10% (2 of 20) | 982.3 | 570 | 1.00 | 980.8 | 977.8 | 0.51 | 0.39 |
| B | 10% (1 of 10) | 0% (0 of 20) | 975.3 | 1426 | 0.94 | 957.6 | 954.2 | 0.15 | 0.68 |
| C | 0% (0 of 10) | 5% (1 of 20) | 983.8 | 732 | 1.00 | 982.7 | 979.6 | 0.07 | 0.67 |
| D | 10% (1 of 10) | 0% (0 of 20) | 977.6 | 1291 | 0.98 | 962.0 | 959.2 | 0.19 | 0.63 |
| E | 0% (0 of 10) | 5% (1 of 20) | 981.9 | 484 | 1.00 | 981.3 | 962.4 | 0.37 | 0.65 |
| F | 0% (0 of 10) | 5% (1 of 20) | 981.3 | 578 | 1.00 | 967.4 | 978.5 | 0.56 | 0.29 |
| G | 0% (0 of 10) | 5% (1 of 20) | 982.0 | 569 | 1.00 | 980.7 | 977.6 | 0.67 | 0.31 |
| H | 0% (0 of 10) | 5% (1 of 20) | 980.2 | 486 | 1.00 | 979.8 | 966.0 | 0.42 | 0.53 |
| I | 0% (0 of 10) | 5% (1 of 20) | 983.3 | 644 | 1.00 | 980.9 | 980.0 | 0.34 | 0.47 |
| J | 0% (0 of 10) | 5% (1 of 20) | 984.3 | 556 | 1.00 | 982.7 | 982.0 | 0.41 | 0.42 |
| K | 0% (0 of 10) | 5% (1 of 20) | 981.7 | 534 | 0.95 | 979.8 | 978.7 | 0.36 | 0.43 |
| L | 0% (0 of 10) | 5% (1 of 20) | 980.7 | 573 | 1.00 | 978.8 | 978.3 | 0.15 | 0.52 |
| M | 0% (0 of 10) | 5% (1 of 20) | 984.7 | 481 | 1.00 | 983.9 | 981.7 | 0.56 | 0.38 |
| no single behavior | 80% (8 of 10) | 40% (8 of 20) | 972.8 | 794 | 0.93 | 965.2 | 962.6 | 0.23 | 0.47 |

Without the entry for which foot leads: a tie, 8 behaviors, 27% of policies with no single behavior.

With the first steps included: a tie, 8 behaviors, 27% of policies with no single behavior.
