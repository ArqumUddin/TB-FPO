# The full plan, and the short one that runs now

Written on 2026-12-14. The full plan would take about **1,600 hours of training, or 66 days without a break**, on the
one GPU there is. There are no resources for that at the moment. So it is written down here in full, its settings stay
in the repository, and a **short plan of about 35 hours** runs in its place. The last section describes the short plan.

Everything in the full plan that has been built can still be started with one command. Nothing was deleted.

## What the project wants to find out

A robot can often solve a task in several ways that earn the same reward. Plain training ends in one of them by luck.
TB-FPO trains several behaviors at once, pushes them apart, and lets a judge choose among those that earn the same. The
full plan asks four questions:

1. Do such ties really exist on our tasks? (the census)
2. Can one network hold several behaviors, and does the push keep them apart? (`labels` and `push`)
3. Does the whole method end in the wanted behavior more often than plain training does? (`method` and
   `controls`)
4. Which parts of the method are needed for that, and how good does the judge have to be? (`controls`)

## The whole plan at a glance

The steps are named after their configs. They are the Phases 1 to 9 of `AGENT_INSTRUCTIONS.md`, in that order. Hours are
added up from the real run times of the plain learners, for one run after the other. For `method` and `controls` they are
upper limits, as a run may stop early. The shortest possible run of the method takes a bit more than a third of its limit.

| Step | What it does | Runs left | Hours left | State |
|---|---|---|---|---|
| `learners` | Plain PPO and FPO++ on every task | 8 | 21 | 82 of 90 runs, once the two that are going have ended |
| `census` | Which behaviors turn up by chance | 240 | 98 | Code ready |
| `labels` | Labels without the push | 27 | 38 | Code ready |
| `push_sweep`, `push` | Setting the push, then the push on and off | 66 + 30 | 26 + 26 | Code ready |
| `method` | The whole method, first check | 12 | 20 | Code ready |
| `controls` | The whole method everywhere, all controls | 750 | 1,364 | Code ready, but for the controls named below |
| The real judge, prepared | Preparing the real judge | 0 | 0 | Code ready |
| The real judge, used | Judge check and final runs with it | open | open | Benchmark run on 2026-12-15, see `reports/short_judge_check_findings.md`. Final runs not built |
| Fine-tuning | A policy that learned from examples | open | open | Not built. Needs a go-ahead |

Most runs of the plain learners already shared the GPU with another one, and these are their times. So the waiting time
is about half of this as long as two runs fit side by side.

## The tasks

| Task | Rewards | One FPO++ run | What differs between behaviors |
|---|---|---|---|
| Point mass, a toy | 1 | 4 minutes | The side on which it passes the pillar |
| Walker, two legs | simple, middle, full | 31 to 33 minutes | The gait |
| Push-T, pushing a block | 1 | 27 minutes | The way the block is turned, and how near it comes to the fragile zone |
| xArm7, reaching around posts | 1 | 77 minutes | The route, and how near it comes to the fragile item |
| Spot, four legs | simple, middle, full | 160 minutes | The gait |

"Simple", "middle" and "full" are levels 1 to 3 of the reward ladder (`docs/TASKS.md`). The coefficients are fixed and
are never tuned.

## The two plain learners (`learners`)

Five seeds of PPO and of FPO++ on every task and reward: 90 runs. All 45 of PPO are done, and so are all of FPO++'s
outside of Spot. On Spot, 7 of FPO++'s 15 will be there.

**Left out for now:** FPO++ on Spot with seeds 1 and 2 on all three rewards, and with seed 3 on the simple and the
middle one. `python main.py train --config configs/learners.yaml` trains exactly these.

## The census of ties (`census`)

- 20 seeds per learner, task and reward. The five above count. FPO++ on Spot has 10, as agreed on 2026-12-14.
- Every final policy is measured on 64 episodes: its behavior, its return, and what no reward contains (energy, recovery
  from a push, return under other friction and payload, limp, routes and distance to fragile items).
- Policies are grouped by behavior. There is a tie if two behaviors that are at least delta apart earn within 3% of the
  best return. Both thresholds were fixed before any policy was compared (`configs/census.yaml`).
- Most of the time goes to FPO++ on Spot (40 hours), the walker (24) and the arm (19).

**Afterwards:** stop and report to Arqum. The top returns go into `reference_return` in `configs/rounds.yaml`. Without
them nothing after the census starts. If the walker has no tie, stop and ask.

## Labels without the push (`labels`)

One network trains four labels on every task and reward, with 3 seeds each and nothing that keeps them apart. This shows
that labels train and can be measured one by one. It is also what the push is compared with. Spot takes 26 of the 38 hours.

## The push (`push_sweep` and `push`)

1. **Setting the push** (`configs/push_sweep.yaml`): 16 settings on the point mass and 6 on the walker, with 3 seeds
   each. It tries how wide the ring is, how much return a challenger may give up, and how long it explores and settles.
   A rule that was written down before any run chooses. Its limits are judgment calls that Arqum should see first: a
   challenger has to get away and come back in at least half of the rounds, and the favorite may leave its place in at
   most 10 percentage points more of the rounds than without the push.
2. **Push on and off** (`configs/push.yaml`): 3 seeds each on the point mass, the walker's three rewards and Push-T.

## The whole method, first check (`method`)

The whole method with the simulated judge, which is right 85% of the time: 3 seeds on the point mass and on the walker's
three rewards. This shows whether the loop works at all.

## The full method and its controls (`controls`)

| Group in `configs/controls.yaml` | What it answers | Runs | Hours at most |
|---|---|---|---|
| `method` | How often is the wanted behavior found, on every task and reward? | 130 | 536 |
| `controls` | What happens without one part? 13 versions, such as no push, no gate, a judge that guesses | 260 | 303 |
| `generators` | Is another way to make behaviors as good? Other pushes (SMERL, RePPO), a Gaussian policy, separate networks | 120 | 244 |
| `radius` | How much do the numbers of the search radius matter? | 120 | 140 |
| `judge` | How right does the judge have to be? From 60% to 100% | 100 | 117 |
| `unacceptable` | Does the method admit it when no behavior is good enough? | 20 | 23 |

The runs of a group are those that no group above it has. Seeds are 20 on the walker and Push-T, and 10 elsewhere. All
controls run on the point mass and on the walker with the simple reward. The report compares everything with the plain
learners of the census, per reward. `python main.py animate <run folder>` makes a video of the search of one run.

**Not built:** the control in which the judge's grades are the reward. It is none of the three rewards that are allowed,
so it needs Arqum's word. The controls for fine-tuning belong to that step.

## The real judge, and fine-tuning

- **Preparing** the real judge, a model that looks at pictures: picture strips, questions, the check of the judge,
  and an estimate of calls and images (`python main.py judge-estimate --out <file>`). Nothing is sent. Needs Arqum's
  go-ahead.
- **Using** it: a check of that judge, then the final runs again with it. On 2026-12-15 Arqum approved Claude agents
  as judges, a new session for every question, and local open models under Ollama beside them. The benchmark of those
  judges (`python main.py judge-pairs`, then `python main.py judge-bench`) ran on 2026-12-15: Claude saw clear
  differences, the local 8B and 12B models always chose the first clip. A paid API still needs an approved budget.
- **Fine-tuning** a policy that was trained on examples with both behaviors, on Push-T and then on the arm.

A humanoid comes later still, and needs a go-ahead of its own.

## Decisions that are still open

| Question | Needed before | Recommendation |
|---|---|---|
| Are the limits of the rule that sets the push right? | `push_sweep`, in both plans | Keep them as they are |
| What is the wanted behavior on the arm and on Spot? | `controls`, full plan only | Decide after the census |
| May each label have an output of its own in the critic? On toys the favorite was dragged along without it | Only if `push` shows dragging | Wait for `push` |

## What to check before the full plan goes on

- **Recording memory.** The arm crashed on the GPU until its physics was recorded in another way. The walker and Spot
  still use the old way, and the method scores behaviors far more often than plain training does. The walker was tested
  on 2026-12-14 and is fine. Test Spot first.
- **`controls` is too long in any case.** With a faster or a second GPU, start with the groups `method` (without Spot) and
  `controls`. Those two answer questions 3 and 4 above.
- **Single runs.** A run of the method on Spot takes up to 11 hours. Anything above 12 needs to be asked for.

## How to take it up again

With the `tb-fpo` environment active. All commands skip what is finished. `run` goes on
with what was interrupted, the others start it again.

1. `python main.py train --config configs/learners.yaml` trains the 8 runs on Spot and writes the report.
2. `python main.py census --config configs/census.yaml` runs the census. Then stop, report, and fill in
   `reference_return` in `configs/rounds.yaml`.
3. `python main.py run --config configs/labels.yaml`
4. `python main.py run --config configs/push_sweep.yaml`, put the setting it chooses into `configs/rounds.yaml`, then
   `python main.py run --config configs/push.yaml`
5. `python main.py run --config configs/method.yaml`
6. `python main.py run --config configs/controls.yaml --group method`, and so on, one group after the other. Add
   `--task walker` for a single task.

The walker's runs of the short plan cannot be used here, as they train for half as long. Those of PPO and of the point
mass can.

## The short plan

It asks only the main question: does TB-FPO end in the wanted behavior where plain training finds it by luck? The tasks
are the point mass and the walker with the simple reward.

| Step | Runs | Hours at most | Config |
|---|---|---|---|
| Census | 45 new ones, so that PPO has 20 and FPO++ has 10 per task | 4 | `short_learners.yaml`, `short_census.yaml` |
| Labels | 6, of 3 seeds per task | 1 | `short_labels.yaml` |
| Push | 18 on the point mass to set the push, then 12 with the push on and off | 2 + 4 | `short_push_sweep.yaml`, `short_push.yaml` |
| Method | 6, of 3 seeds per task | 4 | `short_method.yaml` |
| Controls | 30: the method, no push, and a judge that guesses, with 5 seeds each per task | 20 | `short_controls.yaml` |

**What is different.** FPO++ trains on the walker for half as long, as it was within 1 to 2% of its final return by
then. The settings files only list differences from the full plan, so the rules, the thresholds and the rewards are
the same. One number differs: the push sweep chose `rho_max = 3.33` for the critic that is told the route so far,
where the full plan has 6.67. `python main.py census --config configs/short_census.yaml` comes first, and its report still goes to
Arqum before anything else starts. Then `python main.py run --config configs/<config>` for the others, in the order of the
table.

**What it cannot show.**

- That the method works on other robots, tasks or rewards.
- Small differences. With 5 seeds, 5 of 5 can be told from 0 of 5 and from hardly anything else. A judge that guesses may
  well end in the wanted behavior half of the time, and 5 seeds cannot tell that from a method that always does. If the
  first results look good, more seeds on the point mass are the cheapest next step.
- Which of the other parts of the method are needed, and how good the judge has to be.
- That the setting of the push is a good one for the walker, as it is chosen on the point mass.
