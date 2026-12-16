# TB-FPO

[![TB-FPO on the walker, reward level 3: from lying on the floor to walking](reports/videos/hero_level3_seed1.gif)](reports/videos/hero_level3_seed1.mp4)

*TB-FPO on the walker, reward level 3, seed 1: the favorite behavior from round 0 to round 30. The line below it is
the favorite's torso height, round by round, and each gold diamond is a round where Opus picked a new favorite. Click
for the full video.*

A robot can often solve a task in several ways that earn the same reward. Plain training ends in one of them by luck.
TB-FPO trains many behaviors at once, in one policy that gets a label as an input. A bonus pushes the behaviors apart.
Return decides first which one is the favorite, and a judge chooses among those that earn about the same. The reward is
never changed.

The judge is a vision-language model that is told what is wanted. On the walker it is Claude Opus, told the wish "a
proper walking walker that takes proper strides and walks like a human being" and shown short strips of each behavior.
As the method trusts the judge more, the push and the number of behaviors shrink, and the search closes in on one.
`docs/flow-policy-ties-proposal.pdf` has the full idea.

## Where it stands

On the walker's full shaped reward (reward level 3) the method gets from lying on the floor to standing and walking, as
above, and 1 of its 4 seeds walks with real strides, against 2 of 5 for PPO and 0 of 5 for FPO++. On reward levels 1
and 2, which pay mostly for speed, every method crawls, this one included. So it does not beat PPO or FPO++ yet.
`reports/explore_walker_findings.md` says what went wrong and what comes next.

## Watch the search

[![The same run as an ant colony, with Opus's questions](reports/videos/colony_level3_seed1.png)](reports/videos/colony_level3_seed1.mp4)

The same run as an ant colony (click for the video). Every ant is one of the 100 explorers, placed by what it does:
torso height across, how even its strides are up. The queen is the favorite, and the shaded band is the trust region
around her. When Opus is asked, the two ants flash gold and a card shows the strips it saw and its answer. The replay page
`reports/colony/level3_seed1.html` also shows Opus's reasons and every number of each round.
`python main.py watch runs/<config>` shows any run like this in the browser, live while it trains.

## Against PPO and FPO++

[![Every method on every reward level, seed 3](reports/videos/seed3_all_methods.png)](reports/videos/seed3_all_methods.mp4)

Every method on every reward level, for seed 3 (click for the video). On levels 1 and 2 they all crawl. On level 3
they all stand, and they differ in how they move.

[![Every method on reward level 3, seeds 0 to 3](reports/videos/level3_compare.png)](reports/videos/level3_compare.mp4)

Every method on reward level 3, seeds 0 to 3 (click for the video). TB-FPO's seed 1 is the run in the videos above.

| Reward level | TB-FPO | PPO | FPO++ | plain FPO |
|---|---|---|---|---|
| 1, speed only | 981.7 ± 0.9 | 980.4 ± 2.8 | 981.6 ± 0.9 | 960.7 ± 5.0 |
| 2, speed less effort | 965.1 ± 2.6 | 977.1 ± 0.7 | 969.0 ± 1.6 | 912.3 ± 15.8 |
| 3, full shaped reward | 968.7 ± 3.5 | 961.6 ± 2.7 | 964.1 ± 4.7 | 817.4 ± 86.2 |
| Seeds that walk on level 3 | 1 of 4 | 2 of 5 | 0 of 5 | not scored yet |

Final returns out of 1000, mean ± standard deviation over seeds. A seed walks if its walking score is at least 0.5.
No seed of any method walks on levels 1 and 2. `reports/explore_walker.md` and `reports/walker_baselines.md` have
every number.

## How to set up and run

### Setup

Linux and an NVIDIA GPU with a driver for CUDA 13 (580 or newer) are needed, and Miniforge. From the repository
root:

```bash
conda env create -f environment.yml
conda activate tb-fpo
UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX" uv sync --locked --inexact
python -c "from mujoco_playground._src import mjx_env; mjx_env.ensure_menagerie_exists()"   # robot models, 2 GB
```

Conda brings Python, uv and ffmpeg, and every Python package comes from `uv.lock`. The Opus judge is asked through
the `claude` command line (Claude Code), so install it and log in before a run with that judge. A walker run asks it
about 50 to 120 questions. The local judges run under Ollama. `docs/SETUP.md` has how to install it, how to set up a
Mac, and why each version was chosen.

### Run

Everything starts with `python main.py`, from the repository root, and `python main.py --help` lists every command.

```bash
python main.py train --config configs/walker_baselines.yaml                 # PPO, FPO++ and plain FPO on the walker
python main.py run --config configs/explore_walker.yaml --group level3     # TB-FPO with Opus as the judge, 4 seeds
python main.py watch runs/explore_walker                                    # watch the runs as ant colonies, live
python main.py report --config configs/explore_walker.yaml                  # only the report, from the runs there are
python main.py animate runs/explore_walker/<run>                            # a video of the search of one run
```

`--group level1` and `level2` run the other two reward levels. `watch` serves the colonies at
http://127.0.0.1:8000, and `watch runs/explore_walker/<run> --out page.html` writes one run's page that opens offline. A walker run of TB-FPO takes
about an hour on its own on one GPU.

Every command skips what is finished, and `run` goes on where an interrupted run stopped. A config's runs go to
`runs/<config>/`, which is not in git, and its report to `reports/<config>.md`. Every number that affects a result is
in `configs/`. The configs named `short_` are the short plan, and `docs/FULL_PLAN.md` has both plans.

## Folders

- `configs/`: every number that affects a result
- `src/tasks/`: the tasks, their scenes and rewards
- `src/learners/`: FPO++, FPO, PPO and TRPO
- `src/behavior/`: how a behavior is described and measured
- `src/method/`: the push that keeps labels apart, and the rules that choose among them
- `src/vlm/`: the judge that looks at pictures: its prompts, the strips it is shown, and how it is asked
- `src/experiments/`: runs, their reports, and the colony page that `watch` serves
- `runs/`: what the runs write, not in git

## Where to read on

- `reports/`: the results. A report is named after its config, and what was written by hand ends in `_findings.md`.
  `setup.md` has the installed versions and the speed of the simulator
- `reports/videos/`: the videos, and `reports/opus_judge/`: every question put to Opus, with the pictures it saw
- `docs/DECISIONS.md`: why things are as they are, and which code comes from others
- `docs/TASKS.md`: the tasks, their rewards and features
