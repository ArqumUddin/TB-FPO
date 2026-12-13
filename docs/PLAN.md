# Plan for Phases 3 to 7

**Goal:** the code for every remaining phase, written ahead and tested piece by piece. Training runs still
happen phase by phase, in order.

**Spec:** `docs/flow-policy-ties-proposal.tex` (Sections 4 to 7) and `AGENT_INSTRUCTIONS.md`. Where this
plan and the spec differ, the spec wins.

**Shape:** training and deciding are separate. The trainer (`fpopp.py`) only ever sees a label and a bonus.
Everything that decides (`gate.py`, `judge.py`, `schedule.py`, `direction.py`) is plain numpy on measured
numbers, without a simulator. `rounds.py` is the one place where the two meet.

## Rules that hold for every task

- No paid calls, no keys. The judge is the simulated judge until a budget is approved.
- Rewards and their coefficients are never changed. The push is added by the trainer, outside the task.
- Every number that affects a result is in `configs/`. Symbols are named as in Table 1 of the proposal.
- With labels off, the trainer gives exactly what it gives today. Phase 1 and 2 results depend on it.
- No full-method training before the Phase 2 report has been seen.

## Choices the proposal leaves open

| Question | Choice | Why |
|---|---|---|
| Which discount do J and the charge (Eq. 12) use? | None, for both | Epsilon is 3% of the undiscounted return that every table reports. With the learner's 0.995 in the charge only, the walker's push would be five times its allowance. |
| When is a gait charged? | Once the window is full, after the `settle` steps. The mean is over the charged steps | Behavior is measured without those steps too. A half-full window is not a gait. |
| What if an episode was cut short by the staggered start? | Snapshot tasks are not charged for it | Its early snapshots were never taken. |
| Who is the first favorite? | Label 1, with no return on record | The first gate replaces it as soon as any label is ahead. |
| What does the scout do? | It keeps the undirected ring term | That is what zero directedness means for everybody else. |
| How do draws count in leave-one-out accuracy? | They are skipped, but still used in the fit | A draw has no winner to predict. |
| What counts against Q? | Every call, comparisons and grades | Section 4.5 meters both. A round only starts if its worst case still fits. |
| Can the critic foresee a charge that comes at the end of an episode? | It is told the snapshots so far and how much of the episode is over (`inform_critic`, only for the three snapshot tasks). The policy is never told. This goes beyond the proposal's V(s, k) and waits for Arqum's approval | At the goal the state no longer shows the route. In a toy task whose first 10 of 100 steps decide the behavior, the labels hardly separated without it (3 of 3 seeds) and did with it (3 of 3). The objective stays the same. |
| What grade does the simulated judge give? | The hidden utility, scaled to [0, 1] per task | A3 only asks that grades rise with it. |

## Tasks

Each one starts with its tests and ends with a commit.

**Phase 3**
1. **Labels** (`fpopp.py`): `Config.labels` (K, 0 is off) and `label_dim`. One embedding table for the policy and
   one for the critic, appended to the observation. A robot draws its label from the shares when an episode begins
   and keeps it. `fpopp.Trainer` with `start(seed)`, `iterate(state, shares, push)` and `policy(params, label)`
   replaces the single loop, and `train()` becomes a thin user of it.
   *Tests:* off is identical to before; labels change only at episode ends; frequencies follow the shares;
   two labels learn two different actions when paid differently.

**Phase 4**
2. **Features during training** (`features.py`): per-step signals and one shared `finish`, so the windowed and the
   whole-episode feature cannot drift apart. Recorded inside the reset wrapper.
   *Tests:* a full-episode window equals `motion`; streamed snapshots equal `snapshots`; nothing leaks across a reset.
3. **The push** (`spacing.py`): `kernel`, `Push` (center, radius, crowding, weight per label, bandwidth) and
   `charge(z, label, push)`. Ring, target and tether are one formula with different centers and radii.
   *Tests:* zero on the ring, at the target and at home; every charge in [0, K-1]; the total bonus of any episode
   in [-beta(K-1), 0].
4. **Explore and settle**: `Push` builders for both phases and running means of the challengers' behavior.
   *Tests:* on a small task with two equally paid actions, labels separate with the push on and need not with it off;
   with the weight at its floor, no label loses more than the tolerance.

**Phase 5**
5. **Gate** (`gate.py`): five bins, clusters of rivals, the stand-in, the slipped favorite.
   *Tests:* one per bin including its boundary; a chain of judged switches never goes below the stand-in minus epsilon.
6. **Judge** (`judge.py`): `SimulatedJudge(p)`, `vote` with half the answers in each order, call counter, hidden utility.
   *Tests:* the proposal's 0.084 at M=4 and 0.058 at M=8; a draw keeps the favorite; the budget is never exceeded.
7. **Schedule** (`schedule.py`): confidence, retention, openness, radius, weight, shares, grade, stopping.
   *Tests:* the history drawn in Figure 5 of the proposal, number by number.
8. **Direction** (`direction.py`): logistic fit, leave-one-out accuracy, directedness, targets, scout.
   *Tests:* recovers a planted direction; zero below the minimum count and at accuracy 0.5 or lower; targets lie at
   distance rho; the scout is never directed.
9. **Rounds** (`rounds.py`): Algorithm 2, recycling, closing stage, one log entry per round, Vendi score.
   *Tests:* Proposition 2 asserted on every switch; recycling copies the embedding and nothing else; an interrupted
   run continues where it stopped.

**Phase 6**
10. **Controls that change one setting:** no push, no gate, floor only, immediate commitment, choose last, coin, oracle,
    ungraded, undirected, no scout, random direction, constant radius.
11. **Controls that need code of their own:** Gaussian policy, linear bonus, noise schedule, judge as reward (two
    variants), SMERL, separate networks.
12. **Report and animation:** PrefRate, the reward ladder table, realized radius, accuracy of the direction model.

**Phase 7, prepared and not run**
13. **Frame strips, prompts, the offline judge check,** and the estimate of calls and images in
    `reports/phase_7_request.md`.

Each phase gets a script, a config and a `make` target. The whole suite runs before every phase's commit.

## What is most likely to go wrong

- A policy with no behavior at all (every episode ends early) has an infinite spread. It must never become a rival,
  a target or a cluster center.
- Physics that breaks gives a feature that is not a number. It must not reach the reward.
- Every label drops out of the running at once. The favorite then holds, also when its own return has slipped.
- All verdicts so far are draws, or all rivals stood in the same place. The direction must then be off.
- A run is stopped in the middle of a round. It must not count a comparison twice.
