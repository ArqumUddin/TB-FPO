# The plain learners

Runs finished: 36 of 48. Values are mean ± standard deviation over seeds.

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

### walker, reward level 1

| Quantity | ppo | fpopp | fpo |
|---|---|---|---|
| Seeds | 4 | 4 | 4 |
| Final return | 980.4 ± 2.8 | 981.6 ± 0.9 | 960.7 ± 5.0 |
| Time to convergence (s) | 76 ± 11 | 889 ± 269 | 1,082 ± 778 |
| Iterations to convergence | 19 ± 4 | 346 ± 44 | 308 ± 186 |
| Simulator steps to convergence | 18,677,760 ± 3,764,757 | 85,155,840 ± 10,925,499 | 75,755,520 ± 45,755,547 |
| Return on held-out starts | 981.6 ± 1.0 | 981.2 ± 0.9 | 962.9 ± 4.8 |
| Return under a push | 979.5 ± 0.6 | 978.8 ± 1.5 | 953.0 ± 8.0 |
| Return under changed friction | 980.1 ± 0.9 | 978.8 ± 1.6 | 944.2 ± 9.3 |
| Distance from the best | 2.5 ± 2.8 | 1.3 ± 0.9 | 22.2 ± 5.0 |
| Peak GPU memory (MiB) | 2,024 ± 0 | 1,514 ± 3 | 2,022 ± 0 |
| GPU-hours per run | 0.067 ± 0.000 | 0.505 ± 0.061 | 0.647 ± 0.121 |
| CPU time per run (s) | 261 ± 1 | 1,708 ± 130 | 2,356 ± 435 |

### walker, reward level 2

| Quantity | ppo | fpopp | fpo |
|---|---|---|---|
| Seeds | 4 | 4 | 4 |
| Final return | 977.1 ± 0.7 | 969.0 ± 1.6 | 912.3 ± 15.8 |
| Time to convergence (s) | 81 ± 15 | 943 ± 119 | 1,313 ± 1,027 |
| Iterations to convergence | 21 ± 5 | 366 ± 22 | 385 ± 293 |
| Simulator steps to convergence | 20,643,840 ± 4,947,859 | 89,948,160 ± 5,391,805 | 94,679,040 ± 72,047,895 |
| Return on held-out starts | 975.9 ± 1.1 | 968.5 ± 1.4 | 916.8 ± 10.8 |
| Return under a push | 970.4 ± 2.0 | 966.4 ± 0.6 | 903.5 ± 14.8 |
| Return under changed friction | 973.8 ± 1.5 | 964.0 ± 1.9 | 904.6 ± 17.5 |
| Distance from the best | 0.9 ± 0.7 | 9.0 ± 1.6 | 65.7 ± 15.8 |
| Peak GPU memory (MiB) | 2,022 ± 0 | 1,516 ± 3 | 2,022 ± 0 |
| GPU-hours per run | 0.067 ± 0.000 | 0.519 ± 0.062 | 0.687 ± 0.113 |
| CPU time per run (s) | 261 ± 0 | 1,846 ± 223 | 2,499 ± 407 |

### walker, reward level 3

| Quantity | ppo | fpopp | fpo |
|---|---|---|---|
| Seeds | 4 | 4 | 4 |
| Final return | 961.6 ± 2.7 | 964.1 ± 4.7 | 817.4 ± 86.2 |
| Time to convergence (s) | 105 ± 11 | 1,416 ± 342 | 2,530 ± 324 |
| Iterations to convergence | 29 ± 4 | 588 ± 19 | 712 ± 23 |
| Simulator steps to convergence | 28,508,160 ± 3,764,757 | 144,384,000 ± 4,669,440 | 175,104,000 ± 5,533,694 |
| Return on held-out starts | 961.1 ± 2.1 | 965.0 ± 1.8 | 823.1 ± 73.5 |
| Return under a push | 950.9 ± 3.7 | 958.1 ± 3.8 | 778.9 ± 90.3 |
| Return under changed friction | 957.7 ± 1.7 | 959.9 ± 3.7 | 789.2 ± 80.6 |
| Distance from the best | 6.8 ± 2.7 | 4.3 ± 4.7 | 151.0 ± 86.2 |
| Peak GPU memory (MiB) | 2,024 ± 0 | 1,514 ± 4 | 2,022 ± 0 |
| GPU-hours per run | 0.067 ± 0.000 | 0.483 ± 0.118 | 0.719 ± 0.080 |
| CPU time per run (s) | 262 ± 1 | 1,712 ± 401 | 2,616 ± 288 |
