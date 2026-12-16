# What the labels runs showed

Written on 2026-12-14 from `reports/short_labels.md` and `reports/short_labels_proposal_critic.md`. Every run trains K = 4
labels in one network, with the push and the judge off, for 1.1 times the steps of a plain FPO++ run.

## The labels train, and cost little return

- Point mass: every label of every run solves the task. The favorite ends at 84.0 ± 0.4, against 84.5 ± 0.3 for plain
  FPO++ (3 and 10 seeds). The four labels of a run are within 1.3 of each other.
- Walker, reward level 1: the favorite ends at 963.9 ± 3.2, against 967.9 ± 7.8 for plain FPO++. The labels of a run are within
  13 of each other.
- They need about as many steps to converge as plain FPO++: 2% fewer on the point mass, 4% more on the walker.

## Without a push, the labels of a run end as one behavior

- Point mass: the farthest two labels end 0.04 to 0.14 delta apart. On the way they were up to 1.1 to 3.1 delta apart,
  and came back.
- Walker: the farthest two labels end 0.13 to 0.31 delta apart.
- This is what the push is there to change, and it is the baseline the push is measured against.

## The walker's labels are too uneven to be judged

- The episodes of one walker label are 0.57 to 1.34 delta apart (spread), against at most 0.5 for one clear behavior.
  So no walker label is held, in any round of any run, and none would be shown to a judge.
- The same held for 8 of 10 plain FPO++ walkers in the census. The method's runs train four times as long, which may
  help. The limit of half a delta was fixed before any run, and it stays.

## The critic of the proposal does as well as the one told the route, so far

- The point mass ran twice: with the critic told which way an episode has gone so far (`inform_critic`, beyond the
  proposal), and with the proposal's V(s, k).
- Without a push the two cannot differ much, and they do not: return 84.1 ± 0.3 against 84.0 ± 0.4, one behavior at the
  end in every run, and the labels as far apart on the way (up to 3.5 and 3.1 delta).
- The question matters once the push is on. The push tuning runs with both critics, so that its choice is ready for
  either answer.
