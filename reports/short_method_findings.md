# What the first runs of the whole method showed

Written on 2026-12-15 from `reports/short_method.md`. TB-FPO ran with the push, the gate and the simulated judge, which
names the clip with the higher hidden utility with probability 0.85 and grades a clip by its hidden utility. Three
seeds per task. The critic is told the route on the point mass, and `rho_max` is 3.33 (`configs/short_rounds.yaml`).

## The point mass: the wanted route in 3 of 3 runs

- Every run stopped as confident in a favorite with good grades, at a return of 86.0 to 86.1, with 18, 46 and 49 calls.
- In seeds 0 and 2 the judge switched the favorite to a challenger on the other route, once each. In seed 1 the first
  favorite was already on the wanted route, and it was only confirmed.
- Every run ended with two routes held (Vendi score 1.79 to 2.01).

## The walker: the wanted gait in 1 of 3 runs

- Seed 0 found it: the judge switched the favorite once, in round 17, and the run stopped as confident after 23 rounds
  and 27 calls, at a return of 984.0.
- Seeds 1 and 2 spent the simulation budget without it. Their favorites ended at a hidden utility of 0.46 and 0.45,
  just below y_stop 0.5, and are reported as not acceptable.
- In seed 2 the labels held two gaits from round 29, and three at the end (Vendi score 3.62). This is the first time the
  walker held more than one. The judge compared one with the favorite in each of the last 7 rounds and kept the favorite,
  which was right: the challengers' hidden utility was 0.38 to 0.41, the favorite's 0.43 to 0.46.
- So on the walker the judge picked right whenever it was asked. What was missing was a gait good enough to want, not a
  judge that could tell.

## Cost

- The method's walker runs end at 984.9 ± 1.8, the plain FPO++ runs of the census at 967.9 ± 7.8. The method trains
  four times as long, so this is no claim that it learns better.
- A walker run took 1.3 ± 0.3 GPU-hours, against 0.3 for plain FPO++, with the GPU shared.

## What this does not show

- Whether the judge beats chance or the top-return pick. That needs the controls (the coin and no push), which are
  running.
- Anything about a real VLM. The judge is simulated, and its grades are exact.
