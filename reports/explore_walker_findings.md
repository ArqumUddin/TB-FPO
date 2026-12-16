# The walker campaign: what went wrong, what worked, and what I'm trying next

16 December 2026. Twelve runs of TB-FPO (reward levels 1 to 3, seeds 0 to 3, Opus as the judge) against PPO, FPO++ and
plain FPO on the same walker and the same three rewards. The numbers are in `explore_walker.md` and
`walker_baselines.md`, the videos are in `videos/`, and every question I put to Opus, with the pictures it saw, is
in `opus_judge/`.

## The short version

My method did not beat the others. On levels 1 and 2 every method crawls, mine included. On level 3 every method stands,
and one of my four seeds walks with real strides. Final returns are the same as PPO's and FPO++'s.

I don't think this run tested the idea yet, though. The idea is that explorers pushed apart will find different
behaviors, and the judge, told what I want, picks the right one. On levels 1 and 2 the first half never happened: the
tallest of my 100 explorers, in any round of any run, held its body at 0.69 m. A standing walker is at about 1.3 m.
Opus was never shown a single upright gait, so it had nothing to pick. A method that selects can only be as good as
the best thing in its pool, and my pool was all crawls.

The most likely reason is that the push spreads explorers out in every direction at once, and almost none of that
spread goes into standing up. That is cheap to test, and it's the next run.

## What I set out to show

Nobody knows at the start which behaviors exist. So I deploy many explorers (K = 100 labels in one shared flow policy)
and push them apart hard early, even if reward suffers. When they settle, I show a VLM the ones that look different,
and I tell it the wish: "a proper walking walker that takes proper strides and walks like a human being". Its pick
becomes the favorite. As I trust the VLM more, the ring, the push and the number of labels all shrink, until the
search closes in on one behavior. The claim is that this finds proper walking where PPO, FPO and FPO++ crawl or limp.

Levels 1 and 2 are where the claim lives. Level 1 pays only for forward speed, and level 2 takes off a cost for effort and jerky actions.
Neither one cares how the robot moves, so crawling fast is a perfectly good answer for the reward. Whatever upright
walking shows up there has to come from the wish. Level 3 is the shipped reward, which already pays for standing tall.

## What came out

| Level | Method | Final return | Runs that walk (walking score at least 0.5) |
|---|---|---|---|
| 1 | TB-FPO | 981.7 ± 0.9 | 0 of 4 |
| 1 | PPO | 980.4 ± 2.8 | 0 of 5 |
| 1 | FPO++ | 981.6 ± 0.9 | 0 of 5 |
| 1 | plain FPO | 960.7 ± 5.0 | not scored yet |
| 2 | TB-FPO | 965.1 ± 2.6 | 0 of 4 |
| 2 | PPO | 977.1 ± 0.7 | 0 of 5 |
| 2 | FPO++ | 969.0 ± 1.6 | 0 of 5 |
| 2 | plain FPO | 912.3 ± 15.8 | not scored yet |
| 3 | TB-FPO | 968.7 ± 3.5 | 1 of 4 (seed 1, 0.71) |
| 3 | PPO | 961.6 ± 2.7 | 2 of 5 (0.89 and 0.96) |
| 3 | FPO++ | 964.1 ± 4.7 | 0 of 5 (0.07 to 0.43) |
| 3 | plain FPO | 817.4 ± 86.2 | not scored yet |

The walking scores of PPO and FPO++ come from an earlier check of their seeds 0 to 4, using the same score code. Plain FPO
has not been scored yet. My runs used about 640 million simulator steps each, shared by 100 explorers, against
60 million for PPO and 180 million for FPO++ and plain FPO.

## What worked

- **Opus tells walking from not walking.** It graded every crawl 0.03 to 0.05, so it was never fooled by a high
  return. Its grades fell on the right side of the stopping line in all 198 cases on levels 1 and 2, and in 67 of
  78 on level 3. In its own words about one level-3 explorer: "the orange left leg is often held high with the thigh
  horizontal and only touches down briefly, which looks like a limping skip rather than even, human-like alternating
  strides". That's exactly the kind of thing I want it to catch.
- **When there was a real difference, Opus picked the better gait.** On level 3, only 4 of its 204 answers compared
  two gaits whose walking scores differed by 0.2 or more. It picked the better one in 3 of those 4.
- **It found and kept the one real walker.** On level 3, seed 1, Opus switched the favorite to an upright gait with
  alternating strides, graded it about 0.5, and ended up trusting it. That's the only run that reached that state.
- **The explorers now stay apart.** Getting here took four fixes:
  - The push was measured on a different stretch of time than the favorite.
  - The push got weaker the more labels I had.
  - The rule for spotting a rival could never fire on the walker.
  - The shared network learned to ignore the label: the first layer's label weights fell from 0.77 to 0.21.

  With the settle weight on a schedule and the label fed to every layer, 93 to 99 of the 100 explorers stayed clearly
  different after four rounds, where before they all collapsed onto one gait.
- **Exploring did not cost final return.** With 100 explorers and a judge, I ended level with PPO and FPO++ on every
  level, and well above plain FPO.
- **The judge is cheap and fast enough.** 894 questions over 12 runs took a median of 3.6 s each, and cost $14.85 at
  API prices, a median of $1.19 a run. On my subscription it counts against the account's limits instead.
- **Nothing was lost to crashes.** The GPU ran out of memory once and the internet dropped twice. Every run picked up
  from its last saved round.

## What did not work

- **No explorer ever stood up on levels 1 and 2.** The tallest one ever was 0.69 m on level 1 and 0.67 m on level 2.
  Upright is 1.27 to 1.31 m.
- **No walking on levels 1 and 2,** and only 1 of 4 on level 3. That's no better than PPO's 2 of 5.
- **The search never closed in on levels 1 and 2.** Opus never liked anything, so trust never built and 94 to 96 of the
  100 explorers were still alive at the end. That's the right reaction to bad options, but it means the second half
  of my plot (trust grows, the ring, the push and the number of labels shrink) never really got exercised.
- **The explorers drifted back toward the favorite.** On levels 1 and 2 the median distance from the favorite fell from
  about 1.3 to 2 δ in the first rounds to about 0.5 to 1 δ near the end. It fell to 0.2 to 0.5 δ on level 3. That
  happened even though openness x stayed around 0.95, so the push was still meant to be strong.
- **Most of Opus's level-3 comparisons were between near-twins.** 104 of its 204 answers there compared gaits whose
  walking scores were within 0.05 of each other. Counting every verdict, it named the higher-scored gait only 15 of 48
  times. That number is mostly noise from near-ties, but it shows how little real choice the pool offered.
- **The early climb is slow when reward is shaped.** On level 3 the favorite was at only 26 to 36 by round 3, and Opus
  wasn't asked anything until rounds 11 to 14. On levels 1 and 2 crawling paid off so fast (680 to 836 by round 3) that
  Opus was asked from round 5. Even that early, there was nothing upright to show it.
- **It's expensive.** About 2 hours per run with two or three runs sharing the GPU, against minutes for PPO.

## Why I think it went wrong

These are my hypotheses, roughly in order of how much I believe them, with the evidence for each and how to test it.

1. **The push is blind to direction.** Being different in any of the 12 numbers that describe a gait counts the same:
   foot timing, foot height, tilt, speed. Standing up is one narrow, unstable direction among many, and it pays
   nothing at first, so explorers find cheaper ways to be different. The numbers back this up. The trust region lets
   an explorer stand up to about 30 cm taller than the favorite, if it puts all of its distance into torso height.
   In every run the typical explorer sat only 1 to 4 cm from the favorite's height, and 9 in 10 sat within 4 to 15 cm.
   They spent their distance on everything except standing. *Test: push on posture first (torso height and tilt), or
   weight those features more.*
2. **The leash is short, though not as short as I first thought.** The push holds each explorer on a ring at distance
   ρ from the favorite, with ρ_max = 6.67 δ. ρ is an average over the 12 numbers, so one number on its own can move
   √12 ≈ 3.5 times further. On torso height the ring reaches about 30 cm. Getting from a crawl to standing is about
   60 cm, so even an explorer that put everything into height would need two steps. (The first version of this report
   said 9 cm and 7 rings. That left out the √12.) *Test: a ring that can reach standing in one step early on (ρ_max
   around 15 δ) and still shrinks as trust grows.*
3. **The reward wins over the push as training goes on.** The explorers drifting back late, while x stayed high,
   suggests that once the crawl is well learned, the reward's pull on the shared network outweighs the push, and every
   label slides toward the one best crawl. *Test: log the size of the push against the size of the reward's pull per
   round, and tie the push's weight to the return scale.*
4. **The wish steers too little, too late.** My method does steer: verdicts fit a direction, and the scouts are sent
   along it (η, Section 5.8). But on levels 1 and 2 that direction was fitted on Opus's picks between crawls that all
   score 0. And the targets sit only ρ away, so even a good direction couldn't reach standing. *Test: this improves on
   its own if (1) and (2) put real options in front of Opus. Otherwise, let the judge's grades move the ring's centre,
   not just pick.*
5. **Too many explorers for one small network and one budget.** Early on each explorer gets about 1% of the 8192
   robots, from a 4 × 32 flow network with an 8-number label. Learning to stand is a coordinated skill that pays little
   at first, and about 80 robots per explorer may be too few to find it. *Test: K = 20 with the same budget, and a
   wider network.*
6. **My walking score and Opus may not fully agree on "human-like".** The score rates PPO's high-knee march 0.96, but
   Opus calls a hiked knee "awkward". This doesn't explain the crawling. But before I claim anything about gait quality,
   the score needs to look at swing height and symmetry. *Test: add a swing-height gap to the score and re-score every
   final policy.*

## Why I still think the idea is sound

- **The problem I'm attacking is real, and these runs show it.** On levels 1 and 2 every method crawls at about 980
  return. Reward alone gives you a crawler. That's the gap the idea exists to close.
- **The judge half works.** Opus rejected every crawl, agreed with the measured score when the difference was real, and
  trusted the one real walker it was shown. It did that for about a dollar a run.
- **The exploration machinery works mechanically.** After the four fixes the labels stay distinct, and exploring didn't
  cost final return.
- **The failure has a clear place.** What failed is that the pool never had what I wanted in it. A selector can't beat
  plain RL when every option is a crawl. That's a problem with how far and in which direction the explorers search. It
  isn't proof that choosing among explored behaviors with a told judge is a bad idea. And it's testable in one
  2-hour run.

What would change my mind: if explorers still never stand once the push favors posture, or they stand but can't hold it against
the reward's pull. Then pushing apart on its own isn't enough, and the wish has to steer training directly. That moves
my method closer to existing work where a vision-language model's feedback shapes the reward (RL-VLM-F, VLM-RMs), and I'd
have to rethink what's new about it.

## What I'm trying next

In order. Each step decides whether the next one is worth the GPU time.

1. **Posture first, reward level 1, seed 0** (about 2 hours and about 100 Opus calls). Weight torso height and tilt more in
   the push, with the ring as it was. It works if explorers spread 20 cm or more around the favorite's height, and over
   the run some explorer's torso goes above 1.0 m and Opus makes it the favorite. It fails if they still sit within a
   few cm of the favorite's height.
2. **If they spread up but stall short of standing:** widen the ring early (ρ_max around 15 δ), then re-run the same
   seed.
3. **If nobody stands even then: an oracle check.** Start one explorer from an upright policy, such as my
   level-3 seed-1 walker, on level 1. Then see whether the judge and the trust rule keep it alive while the reward pulls
   toward crawling. That tests the selection half on its own.
4. **Fewer explorers or a bigger network:** K = 20 against K = 100 at the same budget.
5. **Only then the full campaign again,** 4 seeds × 3 levels, about 12 hours. Then 10 seeds for anything I'd put in the
   paper. Even with 5 seeds, 5 of 5 against 2 of 5 is only p ≈ 0.08, while 10 of 10 against 4 of 10 is
   p ≈ 0.005.

## Smaller things to fix along the way

- Score every final policy of every learner with the same walking score, including plain FPO, and sharpen it with
  swing height and symmetry.
- Log the push's size against the reward's pull every round, so I can see drift as it happens instead of afterwards.
- Make ρ follow trust from a wide start, instead of being capped at 6.67 δ from the beginning.
- Ask the judge as soon as explorers differ, not only once the favorite's return has climbed (`climbed`, n_open), at
  least on the shaped level where the climb is slow.
- Show Opus a longer clip, or two moments of the same episode. Several of its level-3 reasons talk about one leg's
  timing, which 16 frames only just show.
- TRPO is still paused. It's ready to run in `walker_baselines.yaml` once the GPU is free.

## Where everything is

- Numbers: `explore_walker.md` (my method) and `walker_baselines.md` (PPO, FPO++, plain FPO).
- Videos: `videos/hero_level3_seed1.mp4` follows my seed-1 walker on reward level 3 from round 0 to walking, and
  `videos/colony_level3_seed1.mp4` is the same run as an ant colony, with every question Opus was asked.
  `videos/seed3_all_methods.mp4` shows every method on every level for seed 3, and `videos/level3_compare.mp4` shows
  level 3, seeds 0 to 3, for every method.
- Opus: `opus_judge/answers.jsonl` holds all 894 questions and answers. `opus_judge/sheets/` holds the pictures each run
  showed it, one sheet per run.
- Raw runs, with every round's explorers, are kept on my machine under `runs/explore_walker/`, and the colony page
  replays them.
