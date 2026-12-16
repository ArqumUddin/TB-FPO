# Decisions

Why things are as they are, where the code alone does not say it. The spec is `docs/flow-policy-ties-proposal.tex`, and
its section numbers are used here. `docs/TASKS.md` has the rewards, `docs/FULL_PLAN.md` the runs.

## How the code is built

- Training and deciding are separate. The trainer (`src/learners/fpopp.py`) only sees a label and a bonus. What decides
  (`gate`, `judge`, `schedule`, `direction`) is plain numpy on measured numbers. Only `src/method/rounds.py` has both.
- The push is paid by the trainer, outside of the task. No reward or coefficient changes, and no reported return has it.
- Every reward is in `src/rewards.py`. Those of the playground are named there, not copied. What feeds a formula stays
  with its owner, as do P (`spacing.charge`, which `slope` must match) and Push-T's coverage, which also tells success.
- Without labels the trainer gives exactly what it gave before there were any, so the plain learners stay comparable.
- A config with arms is a study. An arm is the method with a few changes, and a control changes one component only.
- A number that affects a result stands in `configs/`. What has units is a multiple of delta, of epsilon or of the plain
  learner's training, so that nothing is set by hand for one task.
- Every run has its own process, or its peak GPU memory would not be its own. Memory is read from nvidia-smi, as Warp
  allocates outside of JAX.
- The short configs name only what differs from the full ones (`based_on`), so that the two cannot drift apart.

## Where the code goes beyond the proposal

- **The critic is told which way an episode has taken (`inform_critic`). Arqum approved it on 2026-12-15.** The
  proposal's critic is V(s, k). Point mass, Push-T and arm are charged once, on the last step, and by then the state
  does not show the way any more. Such a critic cannot foresee the charge, and the choice that caused it is never held
  to account. On a toy task the labels hardly separated without it (3 of 3 seeds) and did with it (3 of 3). The policy
  is never told, and the objective stays the same.

## What the proposal leaves open

| Question | Choice | Why |
|---|---|---|
| Which discount do J and the charge use? | None | Epsilon is 3% of the undiscounted return. With 0.995 in the charge only, the walker's push would be five times its allowance |
| When is a gait charged? | Once the window is full, after the `settle` steps | Behavior is measured without those steps too, and a half-full window is not a gait |
| What if an episode was cut short by the staggered start? | The three scenes are not charged for it | Its early snapshots were never taken |
| Who is the first favorite? | Label 0, with no return on record | Any label that is ahead replaces it |
| When has a label converged? | After `n_reset` rounds without gaining more than epsilon, once | It is the rule for a stalled challenger, so it adds no number |
| What does the scout do? | It keeps the ring term without a direction | That is what zero directedness means for all others |
| How do draws count in leave-one-out accuracy? | They are skipped, but stay in the fit | A draw has no winner to predict |
| What counts against Q? | Comparisons and grades. A round starts only if its worst case fits | Section 4.5 meters both |
| What if an answer cannot be read? | The pairing has no verdict and the favorite stays | The two orders would not be even any more |
| What does the simulated judge grade? | The hidden utility, from 0 to 1 per task | Grades only have to rise with it |
| What does recycling copy? | The two embeddings, plus noise. With separate networks those too | The proposal speaks of the embedding only |
| How is the policy's loss scaled? | The mean over the stored pairs, and the squared error over the square root of the action size | The learning rate and the clip range come from the authors' code, which does this |

## What a guard is there for

**GPU and simulator**

- **`WARP_STAGED` in `scenes.py`, on the GPU only.** Warp otherwise records a step again for every place in memory that
  its data has lain in. On the arm a recording holds 1 GB, and FPO++ crashed at the 32nd with a third of the GPU still
  free. Staged, the data is copied to one fixed place and recorded once. A CPU records nothing, and Warp refuses the
  mode there. The walker and Spot still use the old way. On the walker the recordings' memory stayed at 32 MiB over
  20 of them (2026-12-14). Spot has not been tested.
- The contact buffer is shared by all robots, so it is sized for the largest batch, and random episodes run in batches.
- The solver's warning about its cap is off. Playground caps it on purpose, and one benchmark printed 38 million lines.
- `main.py` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`. JAX would take 75% of the GPU, and Warp needs memory of its own.
- `strips.py` sets `MUJOCO_GL` if nobody has, as a training machine may have no screen.
- Brax has to be told to normalize observations and to score without noise. It does neither by itself.

**Interrupted runs**

- Files are replaced in one step and flushed first, so a kill leaves the old or the new one. The line of a round is
  written before its checkpoint: a round that was lost is done again and writes the same line.
- Random numbers are drawn anew from the seed and the round, so no generator has to be saved. The judge's state is, so
  that no question counts twice.
- A checkpoint is plain data and names no class of this code, so the code can be moved without breaking it.
- `lock` keeps two processes out of one folder. `check_same` refuses a folder whose run had other settings.
- `result.json` (plain learners) and `outcome.json` (arms) are written last. They mark a finished run.
- Every planned run is described before the first one starts, so that nothing wrong turns up hours later. A crash in one
  run does not stop the others.
- A name that nothing reads, in a config or an arm, is an error. It would otherwise change nothing without a word.

**Numbers that are missing**

- A policy whose episodes all end early has no behavior: infinite spread, and a z that means nothing. It is never a
  rival, a target or a place to be pushed away from.
- A number that is not finite is neither charged nor paid, and comparisons are written so that it never counts as a
  gain.
- Around a step that a time limit ends, the critic has no target, as the next observation is of another episode. The
  bonus of that step is kept: the three scenes have no other one.
- When the allowance shrinks in the middle of an episode, what was charged is not paid back. That would be a reward for
  nothing.
- The inputs of the compiled iteration always have the same type and shape, or it would be compiled for every round.

**Fair comparisons**

- All labels, variants and learners are scored from the same start states, and none of those is from training.
- The sweep of the push uses seeds that no later study has. A setting that was lucky with a seed would look good again.
- Feature scales are measured once and stored. New ones would shift every distance and delta with it. New entries are
  added at the end.
- In a round only what the judge's grade needs is measured. The final policy gets every measurement.

## What the settings in `rounds.yaml` mean

- Units: `rho_min` and `rho_max` are multiples of delta, `e_max` of epsilon. `I_e`, `I_s`, `I_final` and
  `simulation_budget` are multiples of the plain learner's training, and `window` is in seconds.
- `N_land` episodes locate every label when exploring ends, and `N_eval` measure it at the end of a round. `tries` is
  how often one question may be sent. `means_rate` is the weight of the newest iteration in the challengers' running
  means.
- The switches under `rule` are there for the controls. The method has the first value of each:

| Switch | Other values |
|---|---|
| `push: true` | `false`: no bonus at all, the two tethers are gone too |
| `weight: scheduled` | `beta_epsilon`, `beta_max`: held there in every round |
| `settle: true` | `false`: the I_s iterations go on exploring, so that rounds stay as long |
| `gate: true` | `false`: no tie band. The judge meets every label that has a behavior, whatever it earns |
| `commitment: gradual` | `immediate`: w_max from the first verdict on. `last`: equal shares until all labels have converged, then one round of judging |
| `graded: true` | `false`: the openness looks at confidence alone |
| `radius: scheduled` | `rho_min`, `rho_max`: held there |
| `scout: true` | `false`: every challenger is directed |
| `direction: fitted` | `random`: one random direction for the whole run |
| `delivery: kernel` | `linear`: each step is paid along the slope of the push, and an episode's sum stays within the allowance |
| `noise: fixed` | `scheduled`: challengers explore with up to `noise_max` times the noise, and without the push |
| `networks: shared` | `separate`: a policy and a critic per label |
| `policy: flow` | `gaussian`: PPO's loss, with the PPO settings of `learners.yaml` |
| `recognition: none` | `smerl`: labels that solve the task are paid for being recognized, instead of our push |
| `repulsion: ring` | `reppo`: labels are pushed away from those most like them, instead of our push. Needs `networks: separate` |

## Why the numbers are what they are

**Thresholds (`census.yaml`), fixed on 2026-12-13 before any policy was compared**

- `tolerance` 0.03: epsilon as a share of the top return.
- `delta`: half the distance of the two closest drawn motions of a task (`references.py`). The rule never changed. The
  robots' numbers were worked out again the same day, when a trial on 45 PPO policies showed that the first steps have
  to be left out (`settle`), and once more after walkers that limp had been seen: the feature got an entry for which
  foot leads. The report gives the result of the two earlier ways beside it.
- 20 seeds, and 10 for FPO++ on Spot (2026-12-14, agreed): one run takes 2.7 hours. A behavior that one run in ten ends
  in stays unseen in 35% of all sets of ten, and in 12% of sets of twenty.
- `stride` 1.2 s is sure to hold one whole stride. The longest one seen took 1.1 s.

**Plain learners (`learners.yaml`)**

- PPO has the settings that Playground ships for the same kind of task. FPO++ has those of `fpopp_check.yaml`, with the
  discount and reward scale of the PPO beside it, and three times PPO's steps.
- FPO++ on Spot has the authors' network sizes and discount, but 16 flow steps, 8 pairs and 16 updates instead of 64, 32
  and 32, to save time. Chosen on rung 3 with seed 0 from four trials.
- Spot trains with changing commands and is scored on one. From a standstill the reward for speed is almost flat, and
  PPO on rung 3 never starts to walk otherwise.
- `fpopp_check.yaml`: 245,760 steps per round is ours. FPO's 983,040 allow only 61 rounds, and the FPO++ authors' 98,304
  never learned CartpoleBalance. Best average of five combinations on four tasks. `fpopp_check_long.yaml` asks whether
  FPO++ is slower than FPO or stops short of it. `fpo_check.yaml` is compared by `sampled_return`, as FPO's scores are.

**The method (`rounds.yaml`)**

- From the proposal: K, M, and from its Figure 5 n0, w_max and rho_min = 0.15 rho_max.
- Placeholders until the sweep has chosen: rho_max, e_max, I_e, I_s, noise_max. e_max is ten epsilon, as in the walker
  of Section 5.2. A round is a tenth of a plain run.
- `simulation_budget`: four plain runs, about 35 rounds. Q covers 30 of the worst rounds.
- `L_min` 8: a coin gets three quarters of 4 verdicts right in 31% of cases, and of 8 in 14%.
- `strength` 1: among 0.01 to 100 it gave the best or an equal cosine with a planted direction.
- `eta_max` 0.8: a fifth of every target stays random. `n_reset` 5: half a plain run. `y_stop` 0.5: closer to the wanted
  motion than to the unwanted one.
- `utility`: 0 and 1 are two drawn motions, known without any trained policy. To be confirmed by Arqum. The arm and Spot
  have none yet, so nothing with a judge starts on them.
- `reference_return` is filled in from the census, once Arqum has seen its report. Without it nothing starts.

**The sweep of the push (`push_sweep.yaml`), its rule fixed on 2026-12-14 before any run**

- On toys no challenger left its place in any of 23 runs, so the push may be too weak or exploring too short.
- A setting passes on a task if a challenger got away and came back in at least half of the rounds (`found`), and the
  favorite left its place in at most 10 points more of the rounds than without the push (`dragged`, 3 of 30 rounds). The
  first half of a run does not count (`left_out`), as the labels still learn the task.
- Of those that pass on every task, the one that holds the most behaviors is taken, by its worst task. Up to `equal`
  fewer count as many, and then the cheaper one is taken. If none passes, none is taken.
- It goes by returns and places alone. The present values are written out again in it, so that it stays what it was
  after `rounds.yaml` has changed.
- e_max stops at twice the present value: at 33 the allowance is the whole top return.

**Studies**

- `labels`: ten rounds, as much training as a plain learner gets. Equal shares and no recycling, as both belong to the
  confidence in a favorite, and nobody is asked here.
- `push`: twenty rounds, about ten to learn the task and ten to see whether behaviors are still held.
- `controls`: one real task, as 13 controls everywhere would take nine months. The walker on rung 1 is the proposal's
  own example. If the census finds no tie on it, they have to move. Ten seeds tell a rate of 90% from 20%, not from 70%.
- `checks` in `controls.yaml` names the tasks that only check the code, and its report calls them no result. In the
  full plan that is the point mass. The short plan has only the point mass and the walker, so there the point mass is
  half of the result, and `short_controls.yaml` has no check.
- `nothing acceptable` asks for three times the way to the wanted motion, which no policy can reach.
- Hours at most of the groups in `controls`: method 505, controls 295, judge 115, generators 240, radius 140,
  unacceptable 23. In `push_sweep`: point mass 7, walker 19.
- Short plan: the walker trains half as long, as its runs were within 1 to 2% of their final return by then, and epsilon
  is 3%. Chosen on 2026-12-14, after those runs had been seen. Five seeds tell 5 of 5 from 0 of 5 and hardly more. What
  its sweep chooses goes into `short_rounds.yaml`. `labels.yaml` writes out the push settings it ran with, as
  `push_sweep.yaml` does, so that a choice written in later leaves its finished runs as they are.
- The point mass tuning chose `rho_max` 3.33 with the critic told the route (`short_rounds.yaml`), and kept the present
  values with the proposal's critic (`short_rounds_proposal_critic.yaml`). Once the critic told the route was
  approved, the steps after it use `short_rounds.yaml`. The push runs with the proposal's critic were stopped after 5
  of 12, and stay as a record.

**The judge that looks (`judge_check.yaml`)**

- Every question is a paid call or GPU time. A model is asked only by `judge-bench` and by runs whose arm names it.
  Both say how many calls they may make before the first one, and stop if that is more than the judge's `cap`.
- A gait is shown for two strides, as a limp cannot be told from one step. The right legs are tinted, or nobody could
  see which leg does what. The camera keeps its height, so that the height of a robot can be seen.
- The judge is told what has to be done and never how. That the red item is fragile is said, as the picture cannot show
  it.
- In its `strips`, `every` is in control steps, and `first` is where the window starts. A value `{guess: n}` is not
  known yet.
- A reply has to be an answer as a whole. Looking for one inside it would also find the one in "not the first".

**The judges side by side (`judge-bench`)**

- On 2026-12-15 the owner approved Claude agents as judges, with a new session for every question, and a benchmark of
  local models.
- Claude is asked through the `claude` CLI on the owner's login, as there is no API key and none is to be made.
  `--bare` would shut out the most, but it takes only an API key.
- Every Claude question runs in a new empty folder, with a small environment, `--safe-mode`, `--setting-sources
  project`, no tools, no MCP servers, no slash commands and no saved session. A session that starts with tools, MCP
  servers, skills, commands or plugins that are not built in is refused. One check showed what is left: a line of the
  CLI's own before our system prompt, the folder, the date, and a reminder that holds the account's e-mail address.
- Local models run in Ollama, through its own `/api/chat` and not `/v1`, as only that takes `seed` and `num_ctx` and
  gives token counts. Temperature 0, the seed, the context size and `think` come from the config and go with every
  question. Ollama is never started or stopped from here.
- Every question keeps the model that answered, the CLI or server version, the Ollama digest, seconds, tokens, and the
  cost where it is known.
- Pairs come from a pool of `clips` policies, measured and drawn as the method does it. A walker clip takes about 3
  minutes on the CPU, so the pool is bounded, and the pairs are taken among its clips. Only labels within
  `return_band` tolerances of the best in their run are taken, as only those meet the judge. Pairs whose utilities
  are closer than `min_gap` are left out, as no answer about them is right or wrong. Both values are guesses.
- The point mass has no candidates 4 δ or more apart, so that range stays empty, and the report says so.
- A sample of `repeats` questions is asked a second time. If the answers repeat, M answers in one order are not M
  independent ones, as A2 assumes.
- A reply is read if it has the two lines, with blank lines allowed between them. The first benchmark refused a blank
  line there, and Sonnet often writes one. Every kept reply is read again by today's reader, and a question counts
  the first of its replies that can be read, so a reply that was refused then counts as what it says. The calls spent
  asking again stay in the cost.

## The method with a judge that looks (`short_vlm.yaml`)

- An arm names a judge of `judge_check.yaml` in place of `judge: true`, and the study names that file (`judges`).
  The run's config.yaml holds the judge's settings, prompt, strip and words, so a run never goes on with another judge.
- The strips are the benchmark's: the same settings, drawn by `strips.of_label` from the median of the round's N_eval
  episodes. The final policy gets none, as nobody is asked about it.
- A question is sent at most `rule.tries` times (1), not the benchmark's 2. Q counts calls with the rule's tries, and
  the method stays that of `short_controls`. An unreadable reply is then no verdict, as with any judge.
- The cap counts per run, as each run keeps its own archive (`judge/` in its folder). Q (390) is below every cap
  (1000), so Q ends a run first.
- A call counts once it is on record, also if a kill loses its round. The judge counts the larger of the checkpoint's
  calls and the archive's, so a resumed run never asks more than Q in all.
- The model is asked for its facts before anything is trained, so an Ollama that is down stops the run at once.
- The hidden utility stays beside every verdict and grade, in the log and in the archive. The judge sees only the
  strips and the task's words.
- `beside` names the study whose simulated-judge runs the report shows: its arms that differ only in p.
- Qwen chose the first clip in every benchmark answer. It runs here to show what such a judge does to the method.
- Qwen beside a point mass run took the GPU to 15.3 of 16.3 GB, with 6.9 GB of another project on it (2026-12-15).
  Its runs fit only if nothing else trains then. Ollama keeps the model loaded between rounds.

## The journey page (`journey`)

- It tells one story, the point mass's, as a video to watch: both routes around the pillar earn the same return, and
  only the hidden utility, the clearance from the fragile item, says which is wanted. The walker is left for later.
- Lanes: the method with the simulated judge (`short_controls.yaml`), the method with every real judge that has
  finished runs in `runs/short_vlm`, the plain learners, and behind a switch the two controls, no push and coin. A
  folder that is missing leaves its lanes out.
- Whether a run found the wanted route is the rule of the report of the controls: `control_runs.gather` for the
  method and the census, `control_runs.finished` for a real judge's runs, and `control_runs.baseline` for a plain run
  of `runs/short_journey_learners`. So the tallies at the end are those of the reports and never typed in.
- A plain learner's lane takes the runs of `short_journey_learners` once it has any, as they recorded where they went
  at every evaluation; otherwise the census's, of which only the end is known, which the lane says. A result whose
  `snapshots` hold `{steps, z}` moves over training wherever it comes from. Its end is measure.json, else its last
  snapshot; without the clearance its utility is unknown and the run is left out of the share.
- The paths are z times the feature scales, after the middle of the start (`scenes.POINT_MASS_START_X`, y 0): psi
  holds the positions at 8 instants, and z is psi over the scales. A path's route is the side of the pillar at its
  instant closest to the pillar, once it gets past the pillar. A mean of episodes that split runs through the pillar
  and has none. On all 45 final policies of the point mass (30 plain, 15 of the method) this matched the measured
  route. The method's paths come with each run's own scales, a plain run's with those the census measured with.
- The color is the route's, never the label's: blue over the top, amber past the item, gray for none yet. The item
  is red. Orange was too close to that red to tell apart (the validator's normal-vision floor), the amber is not. A
  run that earned too little is drawn faded and does not count, as in the report.
- Every lane runs from 0 to 100% of its own steps, the closing stage included, so all end together. The video holds
  at each beat of the run shown, as long as its caption takes to read, and the speed changes only the clock.
- The captions are made from the log: the routes of the labels, `installed`, `by`, the votes, and c, x and y. The push
  and the search radius grow when x does while the judge grades the favorite low (x = max(1 - c, 1 - ybar)), and
  shrink when x falls as c grows. A repeated verdict that keeps the favorite is said once after each change, and the
  beats of a run are said as they happened, also where they make the method look worse.
- The favorite of a round is the one it leaves behind (`trials.chosen`), so the ring moves at the verdict.
- The seed shown first is the first in which a verdict moved the favorite from the route past the item to the other.
  The picker shows the others, and the method's other lanes follow it by seed number.
- The return under each lane is the benchmark's curve for the method (`trials.curve`) and the median over seeds for
  a plain learner, in which a run that has ended keeps its last return.
- The data is in the page, at four significant digits, so that it opens without a server or a network.

## Snapshots of the plain learners (`short_journey_learners.yaml`)

- With `snapshots` in `evaluation`, a run keeps the parameters of every point of its curve and measures them after
  training, as the census config named there measures a final policy: `measure.measurer`, its episodes and its key. So
  the last snapshot is the run's measure.json, and the curve's seconds stay those of training alone.
- All 64 episodes of the census, not fewer. On the GPU one measurement of the point mass takes 0.4 s after 2 to 3 s of
  compiling, about 10 s for 20 points, and fewer episodes would save little of it.
- Plain FPO is the learner `fpo`, FPO++'s trainer with `objective: fpo`: one ratio from the averaged loss, PPO's clip
  for both signs of the advantage, and only the flow times that integration visits. Every other setting is that of
  FPO++ on the same task, so the two differ only in what FPO++ adds. The learning rate and gradient limit of
  `fpo_check.yaml`, FPO's own, are not used.

## Other people's code

- `policy_loss` in `src/learners/fpopp.py` is ported from https://github.com/amazon-far/fpo-control, commit 8f460e4,
  `isaaclab_experiments/isaaclab_fpo/isaaclab_fpo/algorithms/fpo.py`. That file carries this notice: Copyright (c)
  2021-2025, ETH Zurich and NVIDIA CORPORATION. All rights reserved. SPDX-License-Identifier: BSD-3-Clause. The license
  text is in `licenses/BSD-3-Clause.txt`.
- The training loop and plain FPO follow https://github.com/akanazawa/fpo, commit 418c255, `playground/` (Apache-2.0).
- Push-T has the reward of ManiSkill's PushT-v1 (Apache-2.0, commit bbf04bd). With the original reward, PPO gets stuck
  at 50 to 75% coverage.
- SMERL: S. Kumar et al., arXiv:2010.14484, Eq. 5 and Algorithm 1. RePPO: S. Hedayatian et al., arXiv:2610.36425,
  Algorithm 1 and Eq. 9 to 13. What the papers leave open: SMERL's indicator is the true one where the end of an episode
  is in the batch, and else the mean of the label's last episodes. RePPO's signals are measured from their running mean,
  in units of their deviation, and squashed by tanh.
