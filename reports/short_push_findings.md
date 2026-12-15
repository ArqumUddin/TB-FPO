# What the push showed

Written on 2026-12-15 from `reports/short_push_sweep.md`, `reports/short_push_sweep_proposal_critic.md`,
`reports/short_push.md` and `reports/short_push_proposal_critic.md`. The judge is off in all of them.

## Tuning the push on the point mass

- The tuning ran twice, 18 runs each: with the critic told which way an episode has gone so far, and with the proposal's
  V(s, k). Arqum approved the first on 2026-12-15, after both had run.
- With the critic told the route, `rho_max` 3.33 was chosen. A challenger was away from the favorite and back in the band
  in 30 of 30 counted rounds, and the labels held 2.00 behaviors on average, against 1.33 without a push.
- With the proposal's critic, the present values were kept. They did this in 19 of 30 rounds, with 1.63 behaviors.
- Two settings gave up too much return with the critic told the route: `e_max = 20` (81.6 ± 3.1) and `I_e = 0.1`
  (78.6 ± 9.5). Neither passed.

## The push on and off, 3 seeds per task

- Point mass: with the push, all three runs end with two behaviors held (Vendi score 2.03, 2.02 and 2.03). Without it,
  all three end with one (1.00). The push costs 0.7 of return (85.6 ± 0.2 against 86.3 ± 0.1), well inside epsilon.
- Walker: with or without the push, every run ends with one behavior held, at the same return (981.5 ± 1.7 against
  981.7 ± 1.2).
- On the walker the push does move the labels apart. The farthest two labels end 0.52 to 1.90 delta apart, against 0.23
  to 0.32 without it. But the labels it moves are less alike from one episode to the next (spread 0.43 to 0.75 delta,
  against 0.12 to 0.39), so fewer of them count as one clear behavior: 1, 1 and 4 of 4 labels held, against 4 of 4.
- In one walker run (seed 1) a challenger ended 1.90 delta from the favorite, clean and inside the band. The favorite
  itself was too uneven to be held.

## What this means

- The push does what it is meant to on the point mass. On the walker it spreads the labels, but does not yet turn them
  into a second clear gait in the time a run has. That is the main open question of the short plan.
- Training about twice as long as the plain runs helped the walker: its labels now count as one clear behavior from about round
  10, which they never did in the labels runs, and the return rose from 967.9 to about 981.5.
- The runs with the proposal's critic were stopped after 5 of 12, once the critic told the route was approved. They stay
  as a record.
