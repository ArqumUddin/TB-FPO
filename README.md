# TB-FPO

A robot can often solve a task in several ways that earn the same reward. Plain training ends in one of them by luck.
TB-FPO trains several behaviors at once, in one policy that gets a label as an input. A bonus pushes the behaviors
apart. Return decides first which one is the favorite, and a judge chooses among those that earn the same. The reward is
never changed.

The project asks whether this ends in the wanted behavior more often than plain training with PPO or FPO++. So far the
judge is a simulated one. `docs/flow-policy-ties-proposal.pdf` has the full idea.

## Setup

Linux, an NVIDIA GPU and Miniforge are needed. `docs/SETUP.md` has the steps.

## Commands

Run them from the repository root. `python main.py --help` lists all of them.

```bash
python main.py census --config configs/short_census.yaml   # train plain learners, and count which behaviors tie
python main.py run --config configs/short_method.yaml      # run any config with arms, and write its report
python main.py report --config configs/short_method.yaml   # only the report, from the runs there are
python main.py train --config configs/learners.yaml        # train the plain learners of the full plan
python main.py animate runs/<config>/<run>                 # a video of the search of one finished run
```

Finished runs are skipped, and for `run` an interrupted one goes on where it stopped. The configs named `short_` are the
short plan that runs now. The others are the full plan. `docs/FULL_PLAN.md` has both, and the order of the steps.

## Folders

- `configs/`: every number that affects a result
- `src/tasks/`: the tasks, their scenes and rewards
- `src/learners/`: FPO++, FPO and PPO
- `src/behavior/`: how a behavior is described and measured
- `src/method/`: the push that keeps labels apart, and the rules that choose among them
- `src/vlm/`: what a judge that looks at pictures would need. Nothing is sent
- `src/experiments/`: runs and their reports
- `runs/`: what the runs write, not in git

## Where to read on

- `reports/`: the results. A report is named after its config, and what was written by hand ends in `_findings.md`.
  `setup.md` has the installed versions and the speed of the simulator
- `docs/DECISIONS.md`: why things are as they are, and which code comes from others
- `docs/TASKS.md`: the tasks, their rewards and features
