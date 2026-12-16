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
