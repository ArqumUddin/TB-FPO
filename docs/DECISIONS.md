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
  and 32, to save time. Chosen on level 3 with seed 0 from four trials.
- Spot trains with changing commands and is scored on one. From a standstill the reward for speed is almost flat, and
  PPO on level 3 never starts to walk otherwise.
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
- `controls`: one real task, as 13 controls everywhere would take nine months. The walker on level 1 is the proposal's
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

**The proper walk (`utilities: proper_walking` in `rounds.yaml`), set on 2026-12-15**

- What the owner wants of the walker, as the simulated judge's hidden utility and the score that is reported: a tall,
  upright body, both legs doing the same job, and steps taken in turn. A config picks it with `utility: {walker:
  proper_walking}`. The configs there are keep the torso height, so their runs and reports stay as they were.
- It is a product: height, tilt and steps in turn are `gate`s that multiply the score for even legs. In a weighted
  mean, crawlers with even legs and an upright hop on both feet (the drawn hop has no limp) scored above upright
  limpers, and limpers reached y_stop.
- Height: 0 at 0.6 m, 1 from 1.2 m, where the standing term of the walker's own reward is 0.1 and full.
- Tilt: 1 up to 10 degrees, about as far as a person leans when walking, and 0 at 45 degrees, half way to lying.
- Steps in turn: entry 10 of the behavior, the share of the time that both feet are down or both up, in units of its
  scale (0.0908). 1 up to 35%, as a person has both feet down for about a fifth to a third of a walk, and 0 from 75%.
  Crawlers had 37 to 96%, the upright limpers 5 to 62%.
- Even legs: `limp`, 1 up to 0.1 and 0 from 0.6. The most even walkers measure 0.02 to 0.15, as the lift share is
  noisy. The upright walkers on level 3 whose one foot drags measure 0.39 to 0.56.
- Measured on 2026-12-15 on every walker there was: all 30 crawlers of `short_learners`, all 10 plain policies on level
  2 and all 15 final policies of the walker in `short_controls` score 0. On level 3, 7 of 10 plain policies score 0.07
  to 0.22, FPO++ seed 1 0.43, and PPO seeds 1 and 4 0.89 and 0.96: by these numbers those two hardly limp. Nobody has
  watched them yet.

**The judge that looks (`judge_check.yaml`)**

- Every question is a paid call or GPU time. A model is asked only by `judge-bench` and by runs whose arm names it.
  Both say how many calls they may make before the first one, and stop if that is more than the judge's `cap`.
- A gait is shown for two strides, as a limp cannot be told from one step. The right legs are tinted, or nobody could
  see which leg does what. The camera keeps its height, so that the height of a robot can be seen.
- The judge is told what has to be done, and since 2026-12-15 what the person who set the task wants (`wishes`), as
  the owner decided: it picks among behaviors that tie on reward, so it has to know what is wanted. That the red item
  is fragile is said in the task, as the picture cannot show it.
- The walker's wish is the owner's own words. Those of the point mass and Push-T are ours, from their hidden utility
  (clearance from the fragile item), and wait for the owner to confirm them. The arm and Spot have no hidden utility
  yet, so their judge is told the task alone.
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
- Its answers were given to the prompt without the wish, so `short_judge_check.yaml` leaves the wishes out. A judge is
  not asked more if its archive holds another prompt than the one its config sends, as the answers would be mixed.

## The method with a judge that looks (`short_vlm.yaml`)

- An arm names a judge of `judge_check.yaml` in place of `judge: true`, and the study names that file (`judges`).
  The run's config.yaml holds the judge's settings, prompt, strip and words, so a run never goes on with another judge.
- Its runs were asked without the wish, so it names `short_judge_check.yaml`, and its unfinished run can go on as it
  began. A run whose judge is told a wish has it in its config.yaml.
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
  strips and the words of the task and its wish.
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

## TRPO (`walker_baselines.yaml`, `trpo_journey.yaml`)

- `src/learners/trpo.py` is single-path TRPO (J. Schulman et al., arXiv:1502.05477). The surrogate's gradient is
  multiplied by the inverse Fisher matrix, using conjugate gradient on Fisher-vector products. Those products are the
  Hessian of the mean KL(old ‖ new) (Appendix C). The step is scaled so that its quadratic KL is `max_kl`
  (β = sqrt(2δ / sᵀAs)). A backtracking line search then takes the longest step whose mean KL is within `max_kl`
  and whose surrogate is higher, or no step at all. The critic is fitted separately, by Adam on the λ-returns of GAE.
- Defaults: `max_kl` 0.01 (the paper's Table 2, Spinning Up's `delta`, Baselines' `mujoco()`). `cg_iters` 10 (the
  paper's k in Appendix C, and both libraries). `cg_damping` 0.1 (Spinning Up's `damping_coeff`, Baselines'
  `mujoco()`). `backtrack_ratio` 0.8 and `backtrack_steps` 10 (Spinning Up's `backtrack_coeff` and `backtrack_iters`;
  Baselines halves the step instead and allows a KL of 1.5 `max_kl`). `value_learning_rate` 0.001 (Spinning Up's
  `vf_lr`, Baselines' `vf_stepsize`). Both libraries take 80 Adam steps per batch: Spinning Up's `train_v_iters`, and
  Baselines' 5 passes over 1,024 steps in minibatches of 64. `value_epochs` 5 times `value_minibatches` 16 also gives
  80. Advantages are standardized per batch, and there is no entropy bonus, as in both. The sources are
  github.com/openai/spinningup `spinup/algos/tf1/trpo/trpo.py` and github.com/openai/baselines `baselines/trpo_mpi/`.
- Everything else is PPO's on the same task, so only the update differs. That covers the Gaussian before tanh, whose
  deviation (softplus + 0.001) comes from the network; the paper and both libraries learn one log deviation for all
  states instead. It also covers the networks, the running normalization of observations, γ, λ 0.95 (Brax's default,
  which our PPO uses), `reward_scaling`, `num_envs` and `unroll_length`.
- A batch updates the normalization statistics before it is learned from, as in PPO and FPO++. The old policy is the
  old parameters with the new statistics, as in Baselines (`ob_rms.update`, then `assign_old_eq_new`), so the ratio
  starts at 1 and the KL at 0.
- One policy step per `num_envs × unroll_length` steps: 20,480 on the point mass and 61,440 on the walker. Robots
  start at staggered points of the episode, as in FPO++. Otherwise they would stay in step, and each batch would hold
  only one stretch of the episode.
- Budgets: the walker gets FPO++'s 180M steps from `learners.yaml`, and the point mass gets FPO's and FPO++'s 30M from
  `short_journey_learners.yaml`, rather than PPO's 60M and 10M. TRPO usually learns more slowly than PPO, and the
  longer curve still passes PPO's budget along the way.
- Check on 2026-12-15 (point mass, seed 0, PPO's 10M steps, shared GPU): the return was 80.8 at 1M steps, 86.6 at
  2M and 86.6 at 10M. PPO's median over the 10 seeds of `short_journey_learners` was 72.2, 84.5 and 85.7. Of 488
  policy steps, 487 were accepted, the largest KL was 0.00999, and training took 4.5 s per million steps after
  compiling (PPO: 3.9).

## The colony page (`watch`)

- One run of the method as a colony, live or replayed: every label is an ant on a map of what it does, as big as its
  share w, with a trail of its last 6 rounds. Dense dashboards were too hard to read, so the text is a header, a
  legend, the labels of the map and the judge's card. The queen is the favorite a round ran with (`favorite`), so
  the crown moves one round after a verdict, as the ring does in the journey. Gray ants are those the gate sets aside
  (`behind`, `mixed`).
- A label dies where it last stood when it leaves the rows (`labels`), has w = 0 or `alive` false; the reason in
  `pruned` goes with its mark. At the end every robot follows the favorite (the closing stage), so the others fade
  without a mark.
- The walker's map: across, torso height (entry 0 times its scale, in metres); up, 1 minus the limp of
  `quality.limp`. Its gaps in duty and lead come exactly from the means in z (entries 8, 9 and 11). z has no peak
  lift per stride, so its lift gap is the gap in the feet's height variation (entries 6 and 7), in the same share.
  On the walkers measured on this machine the limp from z follows the measured one: correlation 0.96 and mean error
  0.04 on 35 plain learners, 0.90 and 0.03 on 18 method runs. To make it exact a round would log `limp`, one number
  per label from `quality.limp` on its evaluation episodes; the page then uses that.
- The corners: crawling below 0.45 m, upright from 1.0 m (the walker reward's stand height is 1.2 m), even strides
  below a limp of 0.15. The point mass is its arena from above, an ant halfway along its label's path (z times the
  scales, as in the journey) and the path a faint line.
- The trust region (the proposal's name; it is a ball in z): rho is a distance D over all entries of z. On a map its half-axes are how far each axis alone
  can move inside it, to first order, rho times the root of d times the length of the axis's gradient in z: for
  torso height rho times the root of 12 times its scale. The share in the lift gap is a ratio of two small
  variations, so evenness is cheap in D and the walker's ellipse is taller than the map: the circle holds the torso
  height but hardly the evenness. On the point mass the half-axes are the shifts of a whole path that stay within
  rho. The tooltip says it is approximate. When the ellipse is taller than the map, only its middle shows and it
  looks like a box, so its label then says that any value of the up axis fits inside it.
- What the judge saw: a round asked the questions numbered `total_calls - calls + 1` to `total_calls` of its archive.
  The answers about one rival are the run of comparisons of the same two strips, the rival's first, as `judge.vote`
  asks them, and the reason shown is the first that picked the winner. A simulated judge has no strips and no
  reasons, so its grades show as a number beside the queen and only its comparisons get a card.
- A rival whose vote is None was never put to the judge: `rounds.decide` names rivals while a run is held open, but
  asks nobody. Such rivals get no card. Until 2026-12-16 they showed as "the judge is asked, no clear answer", which
  made the first rounds of every walker run look as if Opus had been asked when it had not.
- A round lasts 1.3 s at 1x, the ants gliding in the first 0.9 s, plus 2.8 s with a comparison and 1 s with a real
  judge's grade, so that the card can be read.
- Live: the page asks for colony.json every 4 s with the files' tag, so an unchanged run costs a 304, and a line still
  being written waits for the next look. Only the page, its data and the PNG strips of the archive are served, on
  127.0.0.1. `--out` puts the strips in the page. The viewer imports no JAX, so it never touches the GPU of the run it
  watches: the arena is read from point_mass.xml, and the start, the feature entries and the reasons to stop are
  copied, with tests that hold them equal to `scenes`, `animation.entries` and `trials`.
- A study: `watch` given folders that are not one run lists every run in them, up to 4 folders down, on an index at /,
  each linked to its colony at /run/<name>/. The folders are looked through again at every look, so new runs show up
  without a restart. A run is a folder with rounds.jsonl, or with settings.json and config.yaml before its first round.
  `--out DIR` writes DIR/<name>.html per run (folders joined by `__`) and DIR/index.html, each page on its own.
- The index reads only the last whole line of each log. The favorite's return is result.json's once finished, else
  its return in the last round. The limp is outcome.json's measured one, else the last logged (marked "now"). For
  the point mass, the way it goes instead. A run is training while a process holds its lock (seen in /proc/locks, so
  nothing is locked by the viewer), finished with result.json, and stopped otherwise.
- A dead label (alive false or w 0) is left out wherever it appears, also from the plane's axes, so its NaN return and
  z of 0 are never drawn. Rows may change in number from round to round: a list shorter than the rows counts as
  missing for the rows beyond it, and K is the settings' K or the most rows a round had, if more.

## Exploration with many labels (`explore_walker.yaml`)

- On the walker the push hardly moved the labels. The ring was centred on the favorite's z measured without noise
  over whole episodes, while a label pays for a 1.2 s window of its noisy policy. The two differ by 1.1 to 2.6 delta,
  so every label, the favorite too, already sat on the ring, and moving out paid almost nothing. In a probe on the
  CPU, centring on the favorite's running training mean and a 5 s window took P at 3.33 delta from about 0.55 to
  about 0.04. Either alone hardly helped.
- `centre: trained`: the push starts from where training last saw each label (`push.means`, kept in the checkpoint),
  and the ring follows the favorite's running mean during the round. The favorite stays tied to where it began, and
  a settling label to where exploring left it, in the same units. The gate and the judge still use what was measured
  without noise. `window: 5.0` s, 200 steps.
- K = 100 labels in the one shared policy, `label_dim` 8. What grows with K: the two label tables (K x 8), the rows of
  the push, the crowd term of every step (robots x K x d), and most of all the measuring, K (N_land + N_eval)
  episodes a round. `evaluation_batch` measures 25 labels in one call from the same starts, and changes the speed only:
  all 100 with 64 episodes take about 30 s.
- K is K_max. `K_min: 4`: K_alive = K_min + (K - K_min) x, rounded, so the labels thin out on the schedule of rho.
  Labels die at the start of a round: duplicates within delta of a living label that earns more, then those farther
  than rho from the favorite, then the lowest return, and within each the lowest return first. The favorite never
  dies. A dead label draws no robot (w = 0) and is never measured, recycled or revived. The living challengers share
  the allowance, beta = e / (K_alive - 1).
- The log has `alive` and `pruned` (label: reason) every round, and a dead label's return is NaN. A run whose labels
  can die also logs each label's `limp`, `quality.limp` on the round's N_eval episodes, for the colony page. Runs of
  the old settings log neither `limp` nor `trained_radius`, the farthest label from the favorite in the push's units.
- `holds: ruled`: a round is a hold only if the judge ruled. A round without rivals used to count too, so c rose
  while nobody was asked.
- `n_open: 3`: x stays 1 (widest ring, full push, all labels) and nobody is asked until the best favorite so far has
  earned within e_max of the reference return in 3 rounds (`climbed` in the log). Questions about labels that do not
  walk yet teach nothing, and the old walker runs had x = 1 only while learning to walk. Without rulings or grades, c
  and ybar stay 0, so x leaves 1 only as answers come in. The reference return is a setting (`J_top`) only for these
  runs, so older runs keep their settings.
- `asked_max: 3`: the judge meets the 3 best-earning behaviors among the rivals at most, so a round asks at most
  M x 3 + 1 = 13 questions, as with K = 4, and Q = 390 still covers 30 of the worst rounds. Uncapped it would be
  M (K_alive - 1) + 1, 397 with 100 labels. A round starts only if that worst case, counted with the living labels,
  fits in Q.
- `rho_max` 6.67 delta, the proposal's, which the short plan had halved. `e_max` 20 epsilon: the owner accepts that
  early explorers earn little, and the judge still meets only labels within epsilon of the best. `I_e` 0.1: twice the
  exploring of a round, 37 iterations or 9.1M steps.
- 8,192 robots (`explore_learners.yaml`), 4 times the plain learner's, so each of 100 labels gets about 80. Measured on
  2026-12-15: 2.8 GB of GPU memory at most, 136k steps a second. 16,384 took 5.8 GB and ran no faster (131k steps a
  second), and the walker's contact buffer (`naconmax` 50,000 for all robots together) overflowed: about 3 contacts
  a robot drops contacts and so changes the physics. 8,192 never overflowed.
- A round counts the steps of what it measured, K_alive (N_land + N_eval) episodes, so the budget lasts longer as
  labels die. With every label alive that is the old count.
- Levels 2 and 3 have no short census. Their reference returns come from the census's rule (`census.count`, the top
  return of a behavior) on the measured final policies in `runs/learners`: 978.0 and 961.9, from five PPO runs each,
  measured before the feature had the leading foot.
- An old run's config.yaml lacks the new settings. `check_same` takes a missing setting at its default, which is how
  that run ran.

### Why the judge never compared, and what changed (2026-12-16)

The first 100-label walker run (level 3, seed 0) asked the judge nothing in 12 rounds but to grade the favorite. Two
things stopped it. All five settings below default to the old method, and `explore_rounds.yaml` turns them on.

- The push shrank with K. With the crowd summed, P_i lies between 0 and K - 1, so beta = e / (K - 1): with 100 labels
  a label paid at most beta = 577 / 99 = 5.8 a episode for leaving the ring, against returns of 500 to 800, and a
  settling label was tied to its landing point with beta_epsilon = epsilon / 99 = 0.29. Both showed. In round 8 the
  median label landed 2.4 delta from the favorite and settled back to 0.75 delta. From round 10 on no label was delta
  away even after exploring (trained radius 0.68 delta, with rho = 6.67 delta), and in round 11 all 99 were Duplicates.
- `crowd: mean`: P_i(z) = 1/2 [1 - k_h(D(z, z_fav) - rho)] + 1/2 mean over j in F_i of k_h(D(z, zbar_j)), with F_i
  the living challengers other than i (K_alive - 2 of them). Then beta = beta_epsilon + (e_max - beta_epsilon) x with
  beta_epsilon = epsilon, the same for 4 labels or 100. The favorite's tether and a settling label's tether are
  1 - k_h(D) at beta_epsilon, as before, and so now weigh epsilon. In the code the weight is beta / 2 and each fellow
  counts 1 / |F_i| (`spacing.explore` with `fellows`). With 3 labels it is the summed push exactly for every
  challenger; only the tethers are twice as strong. The linear delivery keeps the sum.
- The cap (Proposition prop:cap) still holds. Each bracket of P_i lies in [0, 1], and so does a mean of such numbers,
  so P_i and Phi_i, an average or a single value of P_i, lie in [0, 1]. A dead label has no mean, adds 0 and is not
  counted in F_i. A living one whose mean is not known yet adds 0 but is counted, which only lowers the mean. For two
  policies J~_i(a) - J~_i(b) = [J(a) - J(b)] - beta [E_a Phi_i - E_b Phi_i] > beta - beta = 0 whenever
  J(a) - J(b) > beta. So the allowance is e = beta, at most e_max at x = 1 whatever K, and epsilon at x = 0, where the
  push again moves labels only among returns within epsilon. A tether costs at most beta_epsilon = epsilon.
- Rivals could not form. A Rival needed a spread of at most delta / 2, and on this run no label ever had one: the
  smallest spread in rounds 0 to 11 was 1.09 delta. The favorite itself had 5.6 to 6.2 delta while learning to stand
  (rounds 0 to 3) and 1.24 to 1.52 delta once it walked (rounds 7 to 11). Finished policies of the plain learners do
  fit the old rule (level-3 PPO 0.02 to 0.04 delta, level-1 FPO++ 0.34 to 0.71), so delta / 2 describes a policy that
  has finished training, not one in a run.
- `mixed: excess`: a label at D >= delta is a Rival if its spread beyond the favorite's, sqrt(spread^2 -
  spread_fav^2), is at most D, and Mixed otherwise. The favorite's spread is taken as the wobble that one behavior has
  at this point of training. Why D: were a label's episodes the favorite's behavior a share p of the time and one
  other behavior Delta away the rest, both with the favorite's wobble, it would add p (1 - p) Delta^2 of variance and
  stand at D = (1 - p) Delta, so the rule holds exactly when p <= 1/2: most of its episodes are not the favorite's.
  Beside a steady favorite the rule is D >= spread. Every Rival of the old rule is one of the new, and there is no new
  constant. On this run the labels at D >= delta in rounds 6 to 9 had median spreads of 3.6 to 5.3 delta, earned 70
  to 105 less than the favorite, and their D rose with their spread (correlation 0.8 to 0.9): they were far because
  they wobbled. The rule calls them Mixed, and so does the old one. Two labels that do the same are apart by about
  sqrt((spread_k^2 + spread_fav^2) / N_eval), under 0.5 delta for spreads up to 2.8 delta at N_eval = 64, so D >=
  delta is not a sampling accident once the favorite walks. While all spreads are 5 to 6 delta it could be, but then
  the search is still held open and nobody is asked. `_held` in the log uses the same rule.
- `shown: band`, `tau_share: 0.6` (the owner, 2026-12-16): the judge may see labels that earn at least J_best - tau,
  with J_best the best return of a living label and tau(x) = epsilon + (tau_max - epsilon) x, tau_max = 0.6 J_best.
  Wide open, a label earning 40% of the best is eligible, and once the search closes only near-ties are. The owner's
  case is a fast crawler that earns a lot beside a slow upright walker that earns less: told the wish, the judge must
  be able to pick the walker. So nothing is installed by return: there is no Ahead bin, and the safeguard for a
  favorite that slipped below J_ref - epsilon is off, as both would let return overrule the wish. A label far above
  the favorite stays an explorer, is met by the judge like any other, and dies by pruning once it is outside rho.
  Proposition prop:gate becomes: a new favorite earns at least J_best - tau(x) in the round that installs it
  (`check_switch` with J_best and tau). J_ref stays the best return of any favorite so far and still counts `climbed`;
  it no longer sorts labels. Behind now means below the band, and Behind labels are still recycled after n_reset
  rounds. The log has `J_best` and `tau`.
- `pick: different`: the judge meets the groups most different from the favorite first (by D of each group's best
  earner), still one label per group and at most asked_max = 3 groups, so at most M x 3 + 1 = 13 calls a round. A
  group whose challenger got M / 2 votes or fewer is rejected, and its place is kept as (label, z, round) in the
  standing (`rejected`, saved with the checkpoint; an older checkpoint starts with none). A group whose best earner is
  within delta of a rejected place is that behavior, unchanged, and is not shown. The others come in two tiers, most
  different first in each: groups none of whose labels was ever rejected, then groups with a rejected label that has
  since moved more than delta. Without this the same odd gait, being the most different, would be shown every round,
  and a near-proper walk just beside the favorite would never get its turn. A challenger that won but lost to another
  winner is not rejected. The log has the new rejections (`rejected`) and the groups passed over (`unchanged`).
- Trust still grows from rulings only (`holds: ruled`): n rises in a round in which the judge ruled and the favorite
  kept its place, and a round whose groups were all rejected and unchanged asks only for the grade and is no hold.
- The seed-0 level-3 run started with the old settings and ends with them. As its folder's config.yaml now differs
  from the study's, `check_same` would refuse to resume it; the pool starts other seeds with `--job`, in new folders.
- A probe on 2026-12-16 (`runs/explore_walker_probe`, the simulated judge with `proper_walking`) went on from that
  run's checkpoint after round 11 with all five settings for rounds 12 to 15. beta was 577 per label instead of 5.8,
  and nothing changed: labels landed a median 0.28 to 0.52 delta from the favorite, all 99 were Duplicates in every
  round, and the judge was asked only for the grade. Return rose as in the old run (957 against 955 in round 15). The
  reason lies in the shared network, not in the push: its first layer has been unlearning the label since round 0
  (mean weight norm of the label's 8 inputs 0.76 in round 0, 0.32 in round 9, 0.21 in round 15, with the observation's
  growing from 0.87 to 1.37), so by then a challenger cannot move without the favorite moving too, and the ring
  follows the favorite. The old and the probed run are alike in this to the second digit. What the new settings do
  for a run that has them from round 0, while the label still matters, only such a run can show.

### The label at every layer of the flow network (`label_every_layer`, 2026-12-16)

A fallback in case the stronger push alone does not keep the labels apart. `explore_walker_labelpath.yaml` is
`explore_walker.yaml` with this switch and `settle_weight: scheduled` (next section) on, and with the simulated
judge. Its runs go to `runs/explore_walker_labelpath`.

- How the label enters today. Each network has its own table of K x `label_dim` vectors (8 numbers per label), drawn
  from N(0, 1) and learned. A label's vector is put beside the normalized observation, once, at the input
  (`fpopp._labeled`). The flow network's first layer takes 46 inputs on the walker (observation 24, label 8, flow
  time 8, the partly formed action 6), followed by 4 layers of 32. Nothing treats the tables specially. The policy's
  table is in the policy's optimizer group, so it shares the policy's max_grad_norm clip and its Adam learning rate.
- What fell is the weight on the label, not the label. Measured on the saved policies of the old run (seed 0) as
  the mean norm of the first layer's rows for each group of inputs: the label's 0.76, 0.65, 0.55, 0.49 in rounds
  0 to 3, then 0.32 in round 9, 0.22 in round 15 and 0.21 in round 20. The observation's rose from 0.87 to 1.40, and
  the probe matches to two or three digits. The label vectors themselves hardly moved. Their mean norm went from 2.66
  to 2.38, and the mean distance between two labels' vectors from 3.75 to 3.32 (11% less). What each label adds to
  the first layer (the vector times its weights) went from 2.83 apart to 0.61 apart. So the network did not pull the
  labels together; it stopped listening to them.
- How much the action changes when only the label changes. The states are taken from the favorite's own episodes:
  16 robots, every 20th step from step 40 to 220, zero noise. The measure is the RMS change of the squashed action
  when the favorite's label is swapped for another living one. It was 0.018, 0.026, 0.041, 0.073 in rounds 0 to 3,
  then 0.087 in round 6, 0.083 in round 9, 0.050 in round 15 and 0.058 in round 20 (probe rounds 12 to 15: 0.064 to
  0.053). As a share of how much the favorite's own action changes across those states it fell steadily: 0.41,
  0.29, 0.24, 0.19, 0.11 and 0.12. The critic does not shed the label. Its first layer's label rows grew from 2.83
  (what the initialization gives) to 3.50 in the old run and to 3.24 in the probe. So the switch is for the policy
  only.
- `label_every_layer: true` puts the label's vector beside the input of every layer of the flow network after the
  first, the output layer too (`flow.mlp`, `FlowSettings.repeated`). Each label's own vector then reaches the
  velocity through one layer of weights, and not only through the first layer that unlearned it. To ignore the label
  the network must now unlearn label rows in all 5 layers instead of one. The first layer, both tables and the
  critic stay as they were and start from the same draws; only the later layers have `label_dim` more rows. The
  literature does the same against the same failure. Dieng, Kim, Rush and Blei, "Avoiding Latent Variable Collapse
  with Generative Skip Models" (AISTATS 2019, arXiv:1807.04863), feed the latent to every layer of a decoder that
  would otherwise learn to ignore it. They prove that this raises the mutual information between latent and output,
  and they measure less collapse. D2RL (Sinha et al. 2020, arXiv:2010.09163) concatenates the input to every hidden
  layer of the actor and the critic of SAC, TD3 and DDPG. FiLM (Perez et al., AAAI 2018, arXiv:1709.07871) also
  conditions every layer, by a learned scale and shift; concatenation is the shift alone, and it needs no new kind of
  layer.
- Why not fixed codes. A fixed, well-separated code would stop the vectors from moving, but they hardly moved; it
  does nothing against the falling weights. With K = 100 and 8 numbers per label, orthogonal codes do not exist;
  they would need `label_dim` >= 100, a one-hot code as in DIAYN (Eysenbach et al., ICLR 2019, arXiv:1802.06070)
  and SMERL (Kumar et al., NeurIPS 2020, arXiv:2010.14484). Those feed a fixed skill code at the input only and keep
  it in use because their reward itself depends on the skill: a discriminator pays each skill for being told apart.
  DOMiNO (Zahavy et al., ICLR 2023, arXiv:2205.13521) likewise gives one latent-conditioned network its policy's index
  as an input. A fixed code would also leave a label owning no parameter at all, and recycling would have nothing to
  copy.
- What the switch cannot do. No network keeps labels apart when the training pays all of them for the same action.
  The weights fell because every label is pulled toward one best gait, and the push has to outweigh that pull. The
  switch gives the label more ways in, and the same pull can shrink each of them. If the label rows of the later
  layers fall as the first layer's did, the next step is an output head per label. That is multi-head SAC, whose
  heads only their own task trains (Yang et al., "Multi-Task Reinforcement Learning with Soft Modularization",
  NeurIPS 2020, arXiv:2003.13661, uses it as a baseline).
- The default is the old network to the last bit (`label_every_layer: false` in `rounds.yaml` and in `fpopp.Config`).
  A test compares it with outputs written by the code before the switch, among them the actions of the probe's
  round-15 policy. The learner's settings carry `label_every_layer` only when it is on, so an old run's config.yaml
  reads as before. `check_same` and settings.json refuse to go on with a run under the other network. Pruning,
  measuring and recycling do not touch the network. Recycling still copies the favorite's vector, and with the
  switch that vector reaches every layer. Only a flow policy with labels can have the switch.
- A first check on 2026-12-16 had this switch alone, with the Claude judge (arm `claude-opus-5-5`, level 3, seed 1).
  Its folder stays in `runs/explore_walker_labelpath` as a job that the config no longer plans. It is compared
  with the push-only run of the same seed (`runs/explore_walker_v2/seed1-*`). The GPU was shared, so 15 minutes gave
  only 2 rounds, at 5 minutes each. Measured
  as above. "Share" is the label's change as a share of the change across states. "Later rows" are the label's rows
  in layers 2 to 5. The initialization puts them near 0.89, 0.89, 0.89 and 0.39, and the first layer's near 0.83.

  | Round | Run | Label rows, first layer | Later rows | Action change | Share | Return | Duplicates | Behaviors |
  |---|---|---|---|---|---|---|---|---|
  | 0 | push only | 0.794 | | 0.027 | 0.32 | 33 | 54 | 4 |
  | 0 | every layer | 0.807 | 0.86, 0.89, 0.87, 0.37 | 0.147 | 4.7 | 26 | 8 | 14 |
  | 1 | push only | 0.700 | | 0.038 | 0.24 | 49 | 52 | 4 |
  | 1 | every layer | 0.764 | 0.82, 0.88, 0.86, 0.37 | 0.161 | 1.6 | 36 | 7 | 14 |

  With the switch the labels start apart and stay apart for these two rounds. The trained radius was 1.5 and 4.2
  delta against 0.5 and 0.9, and the round ended with 89 Rivals against 43. The favorite earned about a quarter
  less. The first layer still unlearns the label, at half the push-only rate (5% against 12% in round 1), and the
  later rows have fallen 1 to 4%. The push-only run went on to all 99 Duplicates in rounds 3, 6 and 7, with the
  first layer's label rows at 0.41 and a share of 0.12 by round 7. Two rounds cannot show whether the later rows
  hold.

### A settling label holds its gait inside the band (`settle_weight`, 2026-12-16)

- The strong-push run (`runs/explore_walker_v2/seed1-*`, stopped after round 9 and kept) shows where the labels
  fall back. In rounds 0 to 2, 45 to 52 labels ended the round at D >= delta, with 28 to 43 Rivals. In rounds 3 to 9,
  at most 20 did, and none in rounds 3, 6, 7 and 9. Exploring still worked: the farthest label landed 1.2 to 3.2
  delta from the favorite, and the median landed 0.4 to 1.2 delta out. Settling undid it: the median D at the end of
  the round was 0.2 to 0.6 delta, and from round 6 on 97 to 99 labels were Duplicates. While settling, every
  challenger is tied at beta_epsilon = epsilon (Eq. settlecost, a tether "too weak to block an improvement larger
  than epsilon"). So a label that found another gait slides back to the best one as soon as that pays more than
  epsilon.
- That tether was made for a judge who sees ties only. With `shown: band` the judge may pick any label within tau(x)
  of the best, so a label should keep its gait unless leaving it gains more than the band. `settle_weight:
  scheduled` ties each challenger while settling at the round's planned beta(x), the weight it explored with. The
  favorite stays at beta_epsilon. A tether's term lies in [0, 1], so a settling challenger pays at most beta; with the
  crowd averaged, that is the round's allowance e, as while exploring. At x = 1 a label holds its gait unless it can
  gain more than beta = e_max, 577 on the walker. That is about tau_max = 0.6 J_best, also 577 at J_best = 962. As
  x goes to 0, the band and the tether both narrow to epsilon, so the colony collapses at the end as the owner wants.
  `settle_weight: epsilon`, the proposal's settle, is the default. `explore_walker_settle.yaml` is
  `explore_walker.yaml` with `scheduled` and the simulated judge, and its runs go to `runs/explore_walker_settle`.
- A check on 2026-12-16: both arms on level 3, seed 1, 4 rounds each from round 0, 3 to 4 minutes a round. "Push
  only" is the v2 run of the same seed. D is measured from the favorite, in delta, over the 99 challengers. "Landed"
  is after exploring (median, then farthest); "final" is at the end of the round. "Change" is the action change per
  label change as a share of the change across states, measured as in the previous section.

  | Round | Run | Landed | Farthest | Final | Final >= delta | Dup. / Rival / Mixed | Label rows | Change | Return |
  |---|---|---|---|---|---|---|---|---|---|
  | 0 | push only | 0.65 | 1.39 | 0.91 | 45 | 54 / 36 / 9 | 0.794 | 0.32 | 33 |
  | 0 | settle | 0.74 | 1.98 | 0.52 | 9 | 90 / 0 / 9 | 0.828 | 0.59 | 26 |
  | 0 | settle + every layer | 1.98 | 3.77 | 1.86 | 93 | 6 / 43 / 50 | 0.838 | 3.5 | 23 |
  | 1 | push only | 0.79 | 1.98 | 0.89 | 47 | 52 / 43 / 4 | 0.700 | 0.24 | 49 |
  | 1 | settle | 1.04 | 2.30 | 1.20 | 52 | 47 / 6 / 46 | 0.790 | 0.42 | 29 |
  | 1 | settle + every layer | 1.69 | 4.53 | 1.90 | 93 | 6 / 76 / 17 | 0.811 | 3.3 | 29 |
  | 2 | push only | 0.64 | 2.17 | 1.04 | 52 | 47 / 28 / 24 | 0.630 | 0.22 | 94 |
  | 2 | settle | 1.35 | 5.39 | 0.39 | 5 | 94 / 4 / 1 | 0.735 | 0.27 | 37 |
  | 2 | settle + every layer | 1.97 | 5.12 | 2.83 | 98 | 1 / 83 / 15 | 0.780 | 2.3 | 30 |
  | 3 | push only | 1.13 | 2.38 | 0.39 | 0 | 99 / 0 / 0 | 0.569 | 0.20 | 185 |
  | 3 | settle | 0.91 | 2.89 | 0.52 | 12 | 87 / 6 / 6 | 0.687 | 0.21 | 45 |
  | 3 | settle + every layer | 2.69 | 6.83 | 3.94 | 99 | 0 / 77 / 19 | 0.753 | 2.0 | 31 |

  The scheduled settle alone does not hold the labels. The network still unlearns the label (0.83 to 0.69 in three
  rounds), so there is little left for the tether to hold, and settling still brings most labels back. With the label
  at every layer too, the labels end farther out every round. From round 1 on they are farther after settling than
  when they landed, and the Duplicates fall from 6 to none by round 3. The first layer unlearns the label at about a
  third of the push-only rate, and the label rows of the later layers change by -5% to +1%. The price is return. The favorite earned 31 in round 3
  against 185 with the push only, and against 45 with the settle alone. The search is held open until the favorite
  has earned within e_max of J_top (385 here) in 3 rounds, so if the favorite climbs this slowly, the search stays
  wide for many rounds. Only a longer run can show whether it climbs. Round 0 differs between the push-only and the
  settle runs although their exploring is the same (54 against 90 Duplicates): the GPU does not train the same seed
  twice to the bit, so one seed shows the size of the effect only roughly. The effect of the two switches together
  is many times that.

## The walker comparison (`walker_baselines.yaml`, `explore_walker.yaml`)

- Asked for on 2026-12-15: every learner on all three walker levels. These are PPO, FPO++, plain FPO, TRPO, and the
  method with many labels judged by Claude Opus told the wish. Ten seeds were planned, then cut to four on 2026-12-16
  to fit the owner's time, as a proof of concept. Four seeds can show that the method finds proper walking, but they
  cannot show that it does so more often than PPO. PPO alternated its legs in 2 of its first 5 level-3 seeds, and
  even 5 of 5 against 2 of 5 gives p ≈ 0.08 by Fisher's exact test. A claim of "more often" needs about ten seeds
  each (10 of 10 against 4 of 10 gives p ≈ 0.005).
- TRPO was paused on 2026-12-16 at the owner's word, to spend the GPU on plain FPO and the method. Its settings stay
  in `walker_baselines.yaml` and `trpo_journey.yaml`; only `--learner fpo` is trained for now.
- The method runs 4 seeds on every level, in about 16 hours on two queues (2026-12-16). A method run takes about
  2 hours: about 31 rounds of 21.5M steps, 3 minutes each.
- `walker_baselines.yaml` holds the four plain learners in one folder, so one report covers them. Plain FPO is FPO++'s
  settings with `objective: fpo`. The 30 PPO and FPO++ runs of `learners.yaml` (seeds 0 to 4) were copied in rather
  than trained again; seed 4 stays in the folder beyond the four planned. Their settings, push and evaluation are identical, and `run_missing` skips a job that has a
  result.
- The walking score reported for every learner is measured after training, on the final policies, by the same code.
  So all learners are scored alike, and the score can still be sharpened without training anything again. For example,
  it could count uneven swing heights, which the films showed in the PPO seeds that alternate.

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
