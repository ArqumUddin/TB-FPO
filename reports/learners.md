# The plain learners

Runs finished: 82 of 90. Values are mean ± standard deviation over seeds.

Convergence is the first evaluation from which return stays within 2% of its final value. Times include compiling. The best known return of a task is the highest final return of any run in this report. Held-out starts are drawn from a separate random stream. The push is a sudden change of body speed that repeats through the episode, and the changed friction is 0.5 times the normal one.

## What was found

- **The walker: both learners are equally good.** They are within 1% of each other on all three rewards.
- **Spot: FPO++ is a little behind.** It ends at 48.6 and PPO at 52.1 on level 3, and at 34.5 against 38.0 on level 2. On
  level 1 both are very uneven: 30 and 41 for FPO++, and 20 to 44 for PPO.
- **Spot on level 3: FPO++ handles pushes badly.** Its return falls from 48.6 to 18.4 when the body is pushed, and PPO's
  from 52.1 to 43.9. With less friction it is the other way round on levels 1 and 2: FPO++ keeps 35.5 and 26.6, and PPO
  23.8 and 10.6.
- **The point mass: both learn it.** PPO is ahead by 1.5 points.
- **Push-T and the arm: nobody solves them.** Over 64 episodes each, no final policy puts the block on its outline or
  the arm at its target. No arm gets past the posts. One PPO run on the arm ended at -4.9, far below all
  others. This is recorded as a result, and the tasks and rewards stay as they are.
- **FPO++ needs far more time.** It took 7 to 55 times as long per run as PPO, with three times the steps.

## What to keep in mind

- **The plan was cut short.** FPO++ has 7 of its 15 runs on Spot: two on levels 1 and 2, and three on level 3. The other 8
  were dropped on 2026-12-14 for want of GPU time. The order of the queue decided which ones, and not their results.
  `docs/FULL_PLAN.md` says how to add them.
- **FPO++ had three times PPO's steps.** With as many as PPO it fell short on six of ten standard tasks, which the next
  section shows. So equal returns here do not mean equal efficiency.
- **FPO++'s settings for Spot came from four trials on level 3 with seed 0.** They were chosen by return, so level 3 may
  look a little better than it should. PPO has the settings that Playground ships.
- **Spot's training command was changed once, for both learners.** At first it was always 1 m/s forward, and all five PPO
  runs on level 3 learned to stand still. Since then training draws the shipped random commands. The reward did not change.
- **Score without noise.** Return is measured with the policy's randomness switched off. On Spot, FPO++ can be much worse
  that way while it still learns. One run on level 1 ended at 30.0 without noise and at 38.9 with it.
- **Times are too long.** Most runs shared the GPU with other work, so the times are upper limits, above all those of
  FPO++. They were not measured again on a free GPU.
- **The arm's physics is recorded in two ways.** FPO++ crashed on the arm until the recording was changed
  (`src/tasks/scenes.py`). PPO's runs on the arm were made before that. Only speed and memory should differ.
- **A high score is not a good walk.** Some walkers with a top return limp. That is what the census measures.

## Is our FPO++ sound?

FPO's ten Playground tasks, zero-sampled, mean ± standard deviation over seeds. With FPO's own number of simulator steps FPO++ falls short on six of them, so those six were trained again with three times as many and nothing else changed.

| Task | FPO | FPO++, same steps | FPO++, three times the steps |
|---|---|---|---|
| BallInCup | 966 (1 seed) | 723 ± 406 | 974 ± 0 |
| CartpoleBalance | 996 (1 seed) | 999 ± 1 | not needed |
| CheetahRun | 914 (1 seed) | 687 ± 51 | 917 ± 13 |
| FingerSpin | 635 (1 seed) | 447 ± 20 | 633 ± 20 |
| FingerTurnEasy | 902 (1 seed) | 445 ± 42 | 891 ± 32 |
| FingerTurnHard | 688 (1 seed) | 254 ± 44 | 724 ± 79 |
| FishSwim | 618 (1 seed) | 368 ± 31 | 653 ± 22 |
| PointMass | 873 (1 seed) | 895 ± 4 | not needed |
| ReacherEasy | 966 (1 seed) | 974 ± 2 | not needed |
| ReacherHard | 950 (1 seed) | 959 ± 11 | not needed |
| **Average** | 851 | 675 | 862 |

FPO's published average is 759.3 (arXiv:2507.21053, Table 1). The FPO column is our own run of it with the same trainer.

## Benchmark

### walker, reward level 1

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 5 |
| Final return | 981.2 ± 3.0 | 981.5 ± 0.9 |
| Time to convergence (s) | 78 ± 12 | 923 ± 245 |
| Iterations to convergence | 20 ± 4 | 354 ± 42 |
| Simulator steps to convergence | 19,660,800 ± 3,932,160 | 87,048,192 ± 10,364,839 |
| Return on held-out starts | 982.0 ± 1.4 | 981.1 ± 0.8 |
| Return under a push | 980.0 ± 1.1 | 979.0 ± 1.4 |
| Return under changed friction | 980.6 ± 1.4 | 978.9 ± 1.3 |
| Distance from the best | 3.1 ± 3.0 | 2.9 ± 0.9 |
| Peak GPU memory (MiB) | 2,024 ± 0 | 1,514 ± 3 |
| GPU-hours per run | 0.067 ± 0.000 | 0.516 ± 0.058 |
| CPU time per run (s) | 261 ± 1 | 1,774 ± 186 |

### walker, reward level 2

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 5 |
| Final return | 977.2 ± 0.7 | 968.5 ± 1.7 |
| Time to convergence (s) | 85 ± 16 | 966 ± 115 |
| Iterations to convergence | 22 ± 5 | 370 ± 21 |
| Simulator steps to convergence | 22,020,096 ± 5,275,546 | 90,882,048 ± 5,115,115 |
| Return on held-out starts | 974.8 ± 2.5 | 968.2 ± 1.4 |
| Return under a push | 969.4 ± 3.0 | 966.3 ± 0.6 |
| Return under changed friction | 972.7 ± 2.8 | 963.5 ± 1.9 |
| Distance from the best | 0.8 ± 0.7 | 9.5 ± 1.7 |
| Peak GPU memory (MiB) | 2,022 ± 0 | 1,514 ± 3 |
| GPU-hours per run | 0.067 ± 0.000 | 0.526 ± 0.056 |
| CPU time per run (s) | 261 ± 0 | 1,878 ± 206 |

### walker, reward level 3

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 5 |
| Final return | 962.2 ± 2.7 | 964.6 ± 4.2 |
| Time to convergence (s) | 116 ± 27 | 1,447 ± 304 |
| Iterations to convergence | 33 ± 9 | 586 ± 17 |
| Simulator steps to convergence | 32,243,712 ± 8,966,704 | 143,917,056 ± 4,176,474 |
| Return on held-out starts | 960.9 ± 1.9 | 965.3 ± 1.7 |
| Return under a push | 950.8 ± 3.2 | 956.8 ± 4.5 |
| Return under changed friction | 957.5 ± 1.5 | 960.4 ± 3.4 |
| Distance from the best | 6.2 ± 2.7 | 3.9 ± 4.2 |
| Peak GPU memory (MiB) | 2,024 ± 0 | 1,513 ± 4 |
| GPU-hours per run | 0.067 ± 0.000 | 0.498 ± 0.108 |
| CPU time per run (s) | 262 ± 1 | 1,777 ± 376 |

### quadruped, reward level 1

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 2 |
| Final return | 35.4 ± 10.1 | 35.7 ± 8.0 |
| Time to convergence (s) | 170 ± 10 | 9,574 ± 3 |
| Iterations to convergence | 601 ± 36 | 1,220 ± 0 |
| Simulator steps to convergence | 98,402,304 ± 5,922,765 | 299,827,200 ± 0 |
| Return on held-out starts | 36.2 ± 9.2 | 36.1 ± 7.3 |
| Return under a push | 26.0 ± 13.1 | 28.5 ± 14.9 |
| Return under changed friction | 23.8 ± 17.3 | 35.5 ± 9.5 |
| Distance from the best | 8.6 ± 10.1 | 8.4 ± 8.0 |
| Peak GPU memory (MiB) | 1,606 ± 0 | 3,632 ± 0 |
| GPU-hours per run | 0.049 ± 0.004 | 2.659 ± 0.001 |
| CPU time per run (s) | 207 ± 14 | 9,640 ± 4 |

### quadruped, reward level 2

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 2 |
| Final return | 38.0 ± 0.6 | 34.5 ± 0.5 |
| Time to convergence (s) | 154 ± 17 | 8,609 ± 477 |
| Iterations to convergence | 535 ± 49 | 1,098 ± 58 |
| Simulator steps to convergence | 87,588,864 ± 8,019,462 | 269,844,480 ± 14,249,842 |
| Return on held-out starts | 38.0 ± 0.5 | 34.6 ± 0.4 |
| Return under a push | 23.3 ± 11.2 | 19.8 ± 4.1 |
| Return under changed friction | 10.6 ± 8.6 | 26.6 ± 5.5 |
| Distance from the best | 0.8 ± 0.6 | 4.3 ± 0.5 |
| Peak GPU memory (MiB) | 1,606 ± 0 | 3,632 ± 0 |
| GPU-hours per run | 0.048 ± 0.003 | 2.658 ± 0.002 |
| CPU time per run (s) | 206 ± 12 | 9,636 ± 6 |

### quadruped, reward level 3

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 3 |
| Final return | 52.1 ± 0.5 | 48.6 ± 1.8 |
| Time to convergence (s) | 107 ± 22 | 8,618 ± 421 |
| Iterations to convergence | 337 ± 89 | 1,125 ± 62 |
| Simulator steps to convergence | 55,148,544 ± 14,507,752 | 276,480,000 ± 15,284,612 |
| Return on held-out starts | 52.1 ± 0.5 | 48.6 ± 1.8 |
| Return under a push | 43.9 ± 6.7 | 18.4 ± 5.3 |
| Return under changed friction | 48.4 ± 0.5 | 40.2 ± 4.1 |
| Distance from the best | 0.7 ± 0.5 | 4.2 ± 1.8 |
| Peak GPU memory (MiB) | 1,606 ± 0 | 3,632 ± 0 |
| GPU-hours per run | 0.047 ± 0.001 | 2.594 ± 0.056 |
| CPU time per run (s) | 202 ± 5 | 9,407 ± 201 |

### push_t

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 5 |
| Final return | 17.8 ± 4.3 | 16.3 ± 0.1 |
| Time to convergence (s) | 132 ± 12 | 820 ± 46 |
| Iterations to convergence | 368 ± 27 | 378 ± 32 |
| Simulator steps to convergence | 60,293,120 ± 4,396,289 | 92,798,976 ± 7,901,862 |
| Return on held-out starts | 17.9 ± 4.3 | 16.4 ± 0.1 |
| Return under a push | not measured | not measured |
| Return under changed friction | not measured | not measured |
| Distance from the best | 7.6 ± 4.3 | 9.1 ± 0.1 |
| Peak GPU memory (MiB) | 734 ± 0 | 1,918 ± 227 |
| GPU-hours per run | 0.038 ± 0.001 | 0.438 ± 0.020 |
| CPU time per run (s) | 152 ± 5 | 1,570 ± 77 |

### xarm_reach

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 5 |
| Final return | 14.3 ± 10.7 | 17.9 ± 1.3 |
| Time to convergence (s) | 339 ± 83 | 4,082 ± 444 |
| Iterations to convergence | 372 ± 11 | 655 ± 72 |
| Simulator steps to convergence | 60,948,480 ± 1,794,777 | 160,923,648 ± 17,734,270 |
| Return on held-out starts | 14.3 ± 10.7 | 17.8 ± 1.3 |
| Return under a push | not measured | not measured |
| Return under changed friction | not measured | not measured |
| Distance from the best | 5.3 ± 10.7 | 1.7 ± 1.3 |
| Peak GPU memory (MiB) | 1,970 ± 0 | 2,598 ± 0 |
| GPU-hours per run | 0.096 ± 0.022 | 1.267 ± 0.043 |
| CPU time per run (s) | 360 ± 79 | 4,589 ± 157 |

### point_mass

| Quantity | ppo | fpopp |
|---|---|---|
| Seeds | 5 | 5 |
| Final return | 86.1 ± 0.5 | 84.6 ± 0.2 |
| Time to convergence (s) | 27 ± 4 | 201 ± 52 |
| Iterations to convergence | 54 ± 20 | 103 ± 0 |
| Simulator steps to convergence | 8,781,824 ± 3,230,599 | 25,313,280 ± 0 |
| Return on held-out starts | 86.0 ± 0.6 | 84.6 ± 0.3 |
| Return under a push | not measured | not measured |
| Return under changed friction | not measured | not measured |
| Distance from the best | 0.5 ± 0.5 | 1.9 ± 0.2 |
| Peak GPU memory (MiB) | 738 ± 0 | 2,025 ± 2 |
| GPU-hours per run | 0.009 ± 0.000 | 0.064 ± 0.016 |
| CPU time per run (s) | 47 ± 0 | 225 ± 46 |
