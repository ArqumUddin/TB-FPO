# The full plan, and the short one that runs now

Written on 2026-12-14. The full plan would take about **1,600 hours of training, or 66 days without a break**, on the
one GPU there is. There are no resources for that at the moment. So it is written down here in full, its settings stay
in the repository, and a **short plan of about 35 hours** runs in its place. The last section describes the short plan.

Everything in the full plan that has been built can still be started with one command. Nothing was deleted.

## What the project wants to find out

A robot can often solve a task in several ways that earn the same reward. Plain training ends in one of them by luck.
TB-FPO trains several behaviors at once, pushes them apart, and lets a judge choose among those that earn the same. The
full plan asks four questions:

1. Do such ties really exist on our tasks? (Phase 2)
2. Can one network hold several behaviors, and does the push keep them apart? (Phases 3 and 4)
3. Does the whole method end in the wanted behavior more often than plain training does? (Phases 5 and 6)
4. Which parts of the method are needed for that, and how good does the judge have to be? (Phase 6)

## The whole plan at a glance

Hours are added up from the real run times of Phase 1, for one run after the other. For Phases 5 and 6 they are upper
limits, as a run may stop early. The shortest possible run of the method takes a bit more than a third of its limit.

| Phase | What it does | Runs left | Hours left | State |
|---|---|---|---|---|
| 0 | Setup | 0 | 0 | Done |
| 1 | Plain PPO and FPO++ on every task | 8 | 21 | 82 of 90 runs, once the two that are going have ended |
| 2 | Census: which behaviors turn up by chance | 240 | 98 | Code ready |
| 3 | Labels without the push | 27 | 38 | Code ready |
| 4 | Setting the push, then the push on and off | 66 + 30 | 26 + 26 | Code ready |
| 5 | The whole method, first check | 12 | 20 | Code ready |
| 6 | The whole method everywhere, all controls | 750 | 1,364 | Code ready, but for the controls named below |
| 7 | Preparing the real judge | 0 | 0 | Code ready, estimate not written. Needs a go-ahead |
| 8 | Judge check and final runs with the real judge | open | open | Not built. Needs a budget |
| 9 | Fine-tuning a policy that learned from examples | open | open | Not built. Needs a go-ahead |

Most runs of Phase 1 already shared the GPU with another one, and these are their times. So the waiting time is about half
of this as long as two runs fit side by side.

## The tasks

| Task | Rewards | One FPO++ run | What differs between behaviors |
|---|---|---|---|
| Point mass, a toy | 1 | 4 minutes | The side on which it passes the pillar |
| Walker, two legs | simple, middle, full | 31 to 33 minutes | The gait |
| Push-T, pushing a block | 1 | 27 minutes | The way the block is turned, and how near it comes to the fragile zone |
| xArm7, reaching around posts | 1 | 77 minutes | The route, and how near it comes to the fragile item |
| Spot, four legs | simple, middle, full | 160 minutes | The gait |

"Simple", "middle" and "full" are rungs 1 to 3 of the reward ladder (`docs/TASKS.md`). The coefficients are fixed and
are never tuned.

## Phase 1: the two plain learners

Five seeds of PPO and of FPO++ on every task and reward: 90 runs. All 45 of PPO are done, and so are all of FPO++'s
outside of Spot. On Spot, 7 of FPO++'s 15 will be there.

**Left out for now:** FPO++ on Spot with seeds 1 and 2 on all three rewards, and with seed 3 on the simple and the
middle one. `scripts/phase_1.py --config configs/phase_1.yaml` trains exactly these.

## Phase 2: the census of ties

- 20 seeds per learner, task and reward. The five of Phase 1 count. FPO++ on Spot has 10, as agreed on 2026-12-14.
- Every final policy is measured on 64 episodes: its behavior, its return, and what no reward contains (energy, recovery
  from a push, return under other friction and payload, limp, routes and distance to fragile items).
- Policies are grouped by behavior. There is a tie if two behaviors that are at least delta apart earn within 3% of the
  best return. Both thresholds were fixed before any policy was compared (`configs/census.yaml`).
- Most of the time goes to FPO++ on Spot (40 hours), the walker (24) and the arm (19).

**Afterwards:** stop and report to Arqum. The top returns go into `reference_return` in `configs/rounds.yaml`. Without
them Phases 3 to 6 refuse to start. If the walker has no tie, stop and ask.

## Phase 3: labels without the push

One network trains four labels on every task and reward, with 3 seeds each and nothing that keeps them apart. This shows
that labels train and can be measured one by one. It is also what Phase 4 is compared with. Spot takes 26 of the 38 hours.

## Phase 4: the push

1. **Setting the push** (`configs/phase_4_push.yaml`): 16 settings on the point mass and 6 on the walker, with 3 seeds
   each. It tries how wide the ring is, how much return a challenger may give up, and how long it explores and settles.
   A rule that was written down before any run chooses. Its limits are judgment calls that Arqum should see first: a
   challenger has to get away and come back in at least half of the rounds, and the favorite may leave its place in at
   most 10 percentage points more of the rounds than without the push.
2. **Push on and off** (`configs/phase_4.yaml`): 3 seeds each on the point mass, the walker's three rewards and Push-T.

## Phase 5: the rule

The whole method with the simulated judge, which is right 85% of the time: 3 seeds on the point mass and on the walker's
three rewards. This shows whether the loop works at all.

## Phase 6: the full method and its controls

| Group in `configs/phase_6.yaml` | What it answers | Runs | Hours at most |
|---|---|---|---|
| `method` | How often is the wanted behavior found, on every task and reward? | 130 | 536 |
| `controls` | What happens without one part? 13 versions, such as no push, no gate, a judge that guesses | 260 | 303 |
| `generators` | Is another way to make behaviors as good? Other pushes (SMERL, RePPO), a Gaussian policy, separate networks | 120 | 244 |
| `radius` | How much do the numbers of the search radius matter? | 120 | 140 |
| `judge` | How right does the judge have to be? From 60% to 100% | 100 | 117 |
| `unacceptable` | Does the method admit it when no behavior is good enough? | 20 | 23 |

The runs of a group are those that no group above it has. Seeds are 20 on the walker and Push-T, and 10 elsewhere. All
controls run on the point mass and on the walker with the simple reward. The report compares everything with the plain
learners of Phase 2, per reward, and adds an animation of the search per task.

**Not built:** the control in which the judge's grades are the reward. It is none of the three rewards that are allowed,
so it needs Arqum's word. The controls for fine-tuning belong to Phase 9.

## Phases 7 to 9

- **Phase 7** prepares the real judge, a model that looks at pictures: picture strips, questions, the check of the judge,
  and an estimate of calls and images (`reports/phase_7_request.md`). It sends nothing. Needs Arqum's go-ahead.
- **Phase 8** checks that judge and repeats the final runs with it. It costs money, so it needs an approved budget.
- **Phase 9** fine-tunes a policy that was trained on examples with both behaviors, on Push-T and then on the arm.

A humanoid comes later still, and needs a go-ahead of its own.

## Decisions that are still open

| Question | Needed before | Recommendation |
|---|---|---|
| May the critic be told which route an episode has taken so far, on the point mass, Push-T and the arm? This goes beyond the proposal (`inform_critic` in `configs/rounds.yaml`) | Phase 3, in both plans | Yes. Without it, labels hardly separated on a toy task |
| Are the limits of the rule that sets the push right? | Phase 4, in both plans | Keep them as they are |
| What is the wanted behavior on the arm and on Spot? | Phase 6, full plan only | Decide after the census |
| May each label have an output of its own in the critic? On toys the favorite was dragged along without it | Only if Phase 4 shows dragging | Wait for Phase 4 |

## What to check before the full plan goes on

- **Recording memory.** The arm crashed on the GPU until its physics was recorded in another way. The walker and Spot
  still use the old way, and the method scores behaviors far more often than plain training does. Test it first.
- **Phase 6 is too long in any case.** With a faster or a second GPU, start with the groups `method` (without Spot) and
  `controls`. Those two answer questions 3 and 4 above.
- **Single runs.** A run of the method on Spot takes up to 11 hours. Anything above 12 needs to be asked for.

## How to take it up again

With the `tb-fpo` environment active. All commands skip what is finished, and go on with what was interrupted.

1. `python scripts/phase_1.py --config configs/phase_1.yaml` trains the 8 runs on Spot and writes the report.
2. `python scripts/phase_2.py --config configs/census.yaml` runs the census. Then stop, report, and fill in
   `reference_return` in `configs/rounds.yaml`.
3. `make phase3`
4. `make phase4-push`, put the setting it chooses into `configs/rounds.yaml`, then `make phase4`
5. `make phase5`
6. `python scripts/phase_6.py --config configs/phase_6.yaml --group method`, and so on, one group after the other. Add
   `--task walker` for a single task.

The walker's runs of the short plan cannot be used here, as they train for half as long. Those of PPO and of the point
mass can.

## The short plan

It asks only the main question: does TB-FPO end in the wanted behavior where plain training finds it by luck? The tasks
are the point mass and the walker with the simple reward.

| Phase | Runs | Hours at most | Settings |
|---|---|---|---|
| 2 | 45 new ones, so that PPO has 20 and FPO++ has 10 per task | 4 | `short_plain.yaml`, `short_census.yaml` |
| 3 | 6, of 3 seeds per task | 1 | `short_phase_3.yaml` |
| 4 | 18 on the point mass to set the push, then 12 with the push on and off | 2 + 4 | `short_phase_4_push.yaml`, `short_phase_4.yaml` |
| 5 | 6, of 3 seeds per task | 4 | `short_phase_5.yaml` |
| 6 | 30: the method, no push, and a judge that guesses, with 5 seeds each per task | 20 | `short_phase_6.yaml` |

**What is different.** FPO++ trains on the walker for half as long, as it was within 1 to 2% of its final return by
then. The settings files only list differences from the full plan, so the method, its rules, the thresholds and the
rewards are the same. `tests/test_short_plan.py` checks that. The commands are `make short2` to `make short6`, with
`make short4-push` before `make short4`. After Phase 2, the report still goes to Arqum first.

**What it cannot show.**

- That the method works on other robots, tasks or rewards.
- Small differences. With 5 seeds, 5 of 5 can be told from 0 of 5 and from hardly anything else. A judge that guesses may
  well end in the wanted behavior half of the time, and 5 seeds cannot tell that from a method that always does. If the
  first results look good, more seeds on the point mass are the cheapest next step.
- Which of the other parts of the method are needed, and how good the judge has to be.
- That the setting of the push is a good one for the walker, as it is chosen on the point mass.
