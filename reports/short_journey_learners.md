# The plain learners

Runs finished: 30 of 30. Values are mean ± standard deviation over seeds.

Convergence is the first evaluation from which return stays within 2% of its final value. Times include compiling. The best known return of a task is the highest final return of any run in this report. Held-out starts are drawn from a separate random stream. The push is a sudden change of body speed that repeats through the episode, and the changed friction is 0.5 times the normal one.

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

### point_mass

| Quantity | ppo | fpopp | fpo |
|---|---|---|---|
| Seeds | 10 | 10 | 10 |
| Final return | 82.6 ± 7.6 | 84.5 ± 0.3 | 86.8 ± 0.1 |
| Time to convergence (s) | 59 ± 19 | 181 ± 34 | 54 ± 15 |
| Iterations to convergence | 54 ± 20 | 103 ± 0 | 24 ± 5 |
| Simulator steps to convergence | 8,912,896 ± 3,228,383 | 25,313,280 ± 0 | 5,849,088 ± 1,110,008 |
| Return on held-out starts | 82.5 ± 7.6 | 84.4 ± 0.3 | 86.7 ± 0.1 |
| Return under a push | not measured | not measured | not measured |
| Return under changed friction | not measured | not measured | not measured |
| Distance from the best | 4.4 ± 7.6 | 2.5 ± 0.3 | 0.2 ± 0.1 |
| Peak GPU memory (MiB) | 762 ± 0 | 1,957 ± 162 | 2,008 ± 0 |
| GPU-hours per run | 0.021 ± 0.003 | 0.059 ± 0.012 | 0.058 ± 0.013 |
| CPU time per run (s) | 90 ± 12 | 235 ± 45 | 230 ± 45 |
