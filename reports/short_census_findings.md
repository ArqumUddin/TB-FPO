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
