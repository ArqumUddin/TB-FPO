# What the controls showed

Written on 2026-12-15 from `reports/short_controls.md`. Three versions ran on the point mass and on the walker, with 5
seeds each: the method (TB-FPO), the method without the push (`no push`), and the method with a judge whose answers are
coin flips (`coin`). The judge is the simulated one, right with probability 0.85 and grading a clip by its exact hidden
utility. The coin's comparisons are random, but its grades are exact as well, which helps it (see the end).

## The point mass: the method 5 of 5, the others 3 of 5

| Version | Wanted route | Judge's calls per run | Judge's switches per run |
|---|---|---|---|
| TB-FPO | 5 of 5 | 18 to 52 | 0 or 1 |
| no push | 3 of 5 | 12 to 37 | 0 |
| coin | 3 of 5 | 68 to 161 | 2 to 12 |

- Without the push no challenger ever tied the favorite, so the judge only ever graded it and never switched. The run
  ends in whichever route the first favorite happened to take, as plain training does (plain FPO++ took the wanted
  route in 7 of 10 runs, PPO in 7 of 20).
- The coin switched back and forth (up to 12 times in a run) and spent two to three times the method's calls. It found
  the wanted route only where it happened to land on it while the grades rose.
- The method's verdicts named the better route 84% of the time (27 of 32), the coin's 29% (32 of 112), and taking the
  higher return would have been right only 19% of the time. On this task the judge's comparisons clearly did the work.
- With the push the labels held more routes (1.39 against 0.93 per round) at no cost in return (86.0 against 86.4).
- With 5 seeds, 5 of 5 and 3 of 5 cannot be told apart statistically (57% to 100% against 23% to 88%). The pattern in
  the calls and switches is much clearer than the success counts.

## The walker: the method 2 of 5, the coin 2 of 5, no push 0 of 5

| Version | Wanted gait | Judge's calls per run | Judge's switches per run |
|---|---|---|---|
| TB-FPO | 2 of 5 (seeds 0 and 3) | 28 to 68 | 0 or 1 |
| no push | 0 of 5 | 36 | 0 |
| coin | 2 of 5 (seeds 0 and 3) | 25 to 80 | 0 to 6 |

- Plain training never found the wanted gait (FPO++ 0 of 10, PPO 0 of 20). The method found it in 2 of 5 runs, and no
  push in none. This is the result that most supports the idea, but 2 of 5 against 0 of 10 is still within chance at
  these numbers (12% to 77% against 0% to 28%).
- The method and the coin succeeded on the same two seeds. On the walker the judge was asked to compare in only a few
  rounds (15 verdicts in 5 runs), and in seed 3 it never switched: the favorite itself got better until its grade passed
  0.5. So on the walker the grades did most of the work, and the coin had exact grades too.
- When the judge did compare, it was right 87% of the time (13 of 15). No run failed because of a wrong verdict.
- Every walker run that failed spent all 36 rounds with its favorite's grade around 0.4, short of y_stop 0.5. What was
  missing was a gait good enough to want, not a judge that could tell.
- With the push the labels moved further apart (0.60 against 0.30 delta), but rarely held two steady gaits before round
  29.

## Cost

- A walker run took about 1.4 GPU-hours for every version, against 0.3 for plain FPO++, which trains a quarter as long.
- The return did not suffer from the push on either task: 984.3 against 984.6 on the walker.

## What this does not show

- That the judge beats chance on the walker. There, the coin did as well as the method, because comparisons were rare
  and its grades were exact. The proposal says the coin's verdicts are drawn at random, and leaves open whether its grades
  should be too. A coin with random grades as well would be the stricter control.
- Anything about a real judge. The next step is the judge benchmark (`python main.py judge-pairs`, then
  `python main.py judge-bench`), which measures how often local open models and Claude name the better clip.
- Whether more rounds would let the walker's favorite reach the wanted gait. Its grade was still rising in several of
  the runs that ran out of budget.
