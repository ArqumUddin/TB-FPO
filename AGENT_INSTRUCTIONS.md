# Instructions for the build agent

Repository: `tb-fpo` (conda environment of the same name).
Owner: Arqum. Machine: Ubuntu 24.04, i9-14900KF, one RTX 5080 (16 GB), Conda through Miniforge.

## 1. What you are building

An implementation of TB-FPO, the method in `docs/flow-policy-ties-proposal.pdf` (the `.tex` is next to it). The proposal is the specification. Section numbers below refer to it. Read Sections 2 to 5 before writing code.

In one paragraph: one flow policy takes a behavior label as an input, so it holds a favorite behavior and several challengers. Challengers are pushed away from the favorite in a space of behavior features by a capped bonus. Return decides first. Challengers whose return ties with the favorite's are compared with it by a judge. The judge's verdicts also indicate a direction in feature space, and challengers are sent mostly that way. A confidence in the favorite sets how widely challengers search and how much of the training the favorite receives. Training ends on the favorite alone.

If the proposal and these instructions disagree, stop and ask. Do not resolve it yourself.

## 2. Rules that hold for the whole build

1. **No paid calls.** Make no call to any paid VLM or other paid API without Arqum's explicit approval of a budget. Until then the judge is the simulated judge of Section 7.1.
2. **No secrets in the repository.** Never write an API key into a file, a notebook, a log, or a commit.
3. **Stop before Phase 7.** Phases 0 to 6 run without supervision. Phase 7 and later need Arqum's go-ahead.
4. **New repository only.** Do not read from, import, or modify `mppi-gps` or `mppi-gps-exploration`. This project does not build on them.
5. **The reward is not yours to tune.** The only rewards allowed are the three rungs of the reward ladder (Section 7.3). The terms on each rung are listed in `docs/TASKS.md`, with coefficients fixed before any run and never adjusted afterwards.
6. **MuJoCo version.** Arqum wants MuJoCo 4.0.x. Check whether MuJoCo Playground, MJX and JAX support it on this GPU. If they do not, stop and report the versions that do work. Do not pick silently.
7. **Everything is configured, seeded and logged.** No number that affects a result lives only in code. Every run writes its config, seed, git commit and package versions next to its outputs.
8. **A failed result is a result.** If a learner cannot solve a task, record that with the same benchmark table and move on. Do not change the task to make it pass.
9. **Do not rename the method's quantities.** Use the proposal's symbols and terms in code and reports (Table 1 of the proposal).

## 3. Step 0: environment (conda plus uv) and layout

Do this before anything else.

1. Create a conda environment named `tb-fpo` with Miniforge. Conda provides the Python interpreter and any non-Python libraries. Pick the Python version that MuJoCo Playground and JAX support, and record it.
2. Install `uv` into that environment. From then on, install every Python package with uv into the active conda environment. Do not use plain `pip` or `conda install` for Python packages.
3. Declare the project's dependencies in `pyproject.toml`. Produce a lock file with uv and install from the lock, so the environment can be rebuilt exactly.
4. Commit `environment.yml` (the conda part), `pyproject.toml` and the uv lock file. Write the exact commands that rebuild the environment from nothing into `docs/SETUP.md`, then delete the environment, rebuild it from those commands, and confirm the tests pass.
5. Confirm that JAX sees the GPU and that a MuJoCo Playground PPO example trains. Record simulator steps per second.
6. If uv and conda do not work together the way this step assumes, stop and report what you found. Do not fall back to another tool silently.

Layout: `src/tb_fpo/` (package), `configs/`, `tests/`, `scripts/`, `reports/`, `docs/`, `runs/` (ignored by git). Tests run with `pytest`. One command, `make test`, runs them all. One command per phase reproduces that phase's report.

## 4. The benchmark every phase reports

Each phase ends with `reports/phase_N.md`. For every method and task in that phase it gives one table with:

| Quantity | Meaning |
|---|---|
| Time to convergence | wall-clock time until return stays within 2% of its final value |
| Iterations and simulator steps | to the same point |
| Generalization | return on held-out start states and, for locomotion, under a push and a friction change |
| Distance from the best | best known return for the task minus the final return |
| Resources | peak GPU memory, GPU-hours, CPU time |

Report the mean and standard deviation over seeds, and state the number of seeds. From Phase 2 on, add the behavior each run ended in.

## 5. Phases

**Phase 0. Setup.** Step 0 of Section 3, in full. Done when the environment has been rebuilt once from `docs/SETUP.md`, `make test` passes, and `reports/phase_0.md` lists installed versions and steps per second.

**Phase 1. The two plain learners.** Gaussian PPO from Playground, and FPO++ (Section 3.4: stored pairs, one ratio per pair, the two-sided objective, zero-sampling at evaluation). Look for the FPO and FPO++ authors' released code first. If the license allows, reuse the loss and record the commit. Otherwise implement it from Section 3.4. Check your FPO++ against a published result on one Playground control task before using it. Then build the four test tasks of Section 7.2, plus the two-route point mass as a quick check of every component:

- **Walking.** The two-legged walker. A humanoid comes later and needs Arqum's go-ahead.
- **Ant.** Use an Ant that runs on the GPU simulator. If Playground has none, look for one built on the same simulator, or port the standard Ant model, and report which you did.
- **Push-T.** The planar Push-T task: round pusher, T-shaped block, target outline, and a fragile zone that is drawn but not rewarded. If no GPU version exists, build it on Playground's interface.
- **xArm7 reaching.** Use the UFACTORY xArm7 model from MuJoCo Menagerie. Do not write the robot model yourself. Mount it at the edge of a table with correct geometry and joint limits, place a target object behind obstacles, and add a fragile item beside one route that is visible and not rewarded. The reward covers reaching the object and avoiding collisions with obstacles and table. State-based observations first.

The walker and the Ant are each run on all three rungs of the reward ladder (Section 7.3): task only, lightly shaped, fully shaped. Push-T and xArm7 reaching use their standard reward only. The plain learner on the fully shaped rung is the quality reference for everything later. For every task you build, write its observation, action, reward terms, termination and features into `docs/TASKS.md`, and add a rendered check that the scene looks right. Done when both learners have a benchmark table on every task and rung.

**Phase 2. Features, measurement, and the census.** Implement the features and the distance (Section 4.2), the per-policy behavior and spread, and the evaluation routine (Section 5.1). Implement the quality measures that no reward contains: for the walker and the Ant, energy per distance, recovery from a standard push, and return under changed friction and payload; for Push-T and xArm7 reaching, the route taken and the minimum clearance from the fragile zone or item. Then run the census of Section 7.1 on every rung: at least 20 seeds per learner per task and rung, cluster the final policies by behavior, and report each cluster's share of seeds, mean return and quality measures. Fix the tolerance at 3% of the top return before looking at the results. **Stop and report to Arqum after this phase.** The census decides whether each task and rung has a tie, and whether the wanted behavior is inside it.

**Phase 3. Labels.** Add the label input, the shares, and per-label evaluation (Section 5.1). Run the control with labels and no bonus. Done when K labels train in one run and each is measured separately.

**Phase 4. The push.** Spacing term, windowed feature, bonus, favorite's tether, explore and settle phases (Sections 5.2, 5.3). Unit tests: the total bonus of any episode lies in [-beta(K-1), 0]; with the weight at its floor, no label's return falls more than the tolerance. Report the number of distinct behaviors held and the Vendi score per round, with the push on and off.

**Phase 5. The rule.** Gate with its five bins and clustering, simulated judge with accuracy p, vote, confidence, grade, radius and weight schedules, directed search with its scout, shares, recycling, stopping, closing stage (Sections 5.4 to 5.9, Algorithm 2). Unit tests for every rule. For directed search: the directed spacing term stays in [0, K-1]; directedness is zero below the minimum number of comparisons and whenever leave-one-out accuracy is 0.5 or lower; the scout is never directed. Assert in code, on every switch of favorite, that the new favorite's measured return is at least the stand-in minus the tolerance (Proposition 2).

**Phase 6. The full method with the simulated judge.** All tasks and rungs, p = 0.85, then the controls of Section 7.4 and the sweep of p. Produce the measurements listed there, including the realized search radius per round, the direction model's accuracy per round, and the round-by-round animation per task. Report the reward ladder as one table per task: for every rung, the plain learner and the method, with the preferred-behavior rate, the three quality measures, the number of reward terms, and the rounds, simulator steps and judge queries until the wanted behavior first became the favorite. Done when `reports/phase_6.md` has that table and the preferred-behavior rate for every control row.

**Phase 7. Stop here.** Prepare, but do not run, the VLM stage: rendering of frame strips, prompt templates, the offline judge check of Section 7.1, and an estimate of the number of calls and images it needs. Write the estimate to `reports/phase_7_request.md` and wait.

**Later, with approval.** Phase 8: judge check and final runs with the VLM. Phase 9: fine-tuning (Section 6) on Push-T, starting from a flow policy pretrained on demonstrations that contain both approaches, then on xArm7 reaching.

## 6. When to stop and ask

- Any paid call, or anything that needs a key.
- MuJoCo 4.0.x cannot be used with Playground.
- The census finds no tie on the walker.
- A task cannot be built as described (no usable Ant, Push-T or xArm7 model), or its license is unclear.
- FPO++ cannot be made to match a published result.
- A phase would need a reward that is not one of the three rungs of Section 7.3, or a change to a rung's coefficients.
- The proposal is ambiguous or seems wrong.
- A single run is projected to take more than 12 hours.

## 7. First message to paste

> Read `AGENT_INSTRUCTIONS.md` and `docs/flow-policy-ties-proposal.pdf` in full. Then do Phase 0 and Phase 1 exactly as written, following every rule in Section 2. Write the reports, commit after each phase, and stop when Phase 2's census report is ready for me.
