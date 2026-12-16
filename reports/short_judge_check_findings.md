# What the judges showed

Written on 2026-12-15 from `reports/short_judge_check.md`. Seven judges answered the same questions: 60 pairs of clips
per task, each pair asked in both orders, and 16 of these questions asked a second time, so 136 questions per task and
272 per judge. The clips come from the short runs on the point mass and the walker. An answer is right if it names the
clip with the higher hidden utility (the point mass: how far the ball stays from the red item; the walker: how high
the torso is). Pairs whose utilities differ by less than 0.05 were left out, as no answer about them is right or wrong.

| Judge | Point mass right | Walker right | First clip chosen | Same answer when asked again | Cost of 272 questions |
|---|---|---|---|---|---|
| simulated, p = 0.85 | 78% | 78% | 50% to 53% | 69% | nothing |
| coin | 44% | 44% | 51% to 56% | 31% | nothing |
| Qwen3-VL 8B, local | 50% | 50% | 100% | 100% | GPU time, 6.3 GB |
| Gemma 4 12B, local | 50% | 52% | 97% to 100% | 100% | GPU time, 1.1 GB |
| Claude Opus 5.5 | 81% | 78% | 51% to 55% | 100% and 94% | $5.17 |
| Claude Sonnet 5.5 | 82% | 62% | 57% | 88% and 75% | $2.43 |
| Claude Haiku 5.5 | 90% | 66% | 47% to 56% | 94% and 69% | $0.20 |

Each accuracy is out of 120 answers, with a 95% interval of about 8 points either way. The costs are those the CLI
reports, at API prices; on the owner's subscription they count against the account's limits instead.

## The local models do not compare the clips: they always choose the first

- Qwen chose the clip shown first in all 240 answers, Gemma in 236 of 240. Swapping the clips swapped their answer, so
  they are right exactly half the time, as a fixed answer is.
- Their reasons are generic ("smoother, more consistent forward motion") and repeat across different pairs. Gemma
  gave the same sentence, word for word, about two different walker pairs.
- On the walker Gemma took in the whole question, both strips included, as about 800 tokens, where Qwen and Claude
  took about 2,400. Gemma may see too little of each frame.
- This is a result about this setup, not about open models in general. Not tried: both clips in one picture, a
  prompt written for these models, thinking turned on, and the larger models (about 30B) that fit on a 48 GB Mac.

## Claude sees clear differences and misses close ones

- On the point mass all three Claude models were right in 80 of 80 answers about pairs 1 δ or more apart. On pairs
  closer than 1 δ, Opus was right in 42% and Sonnet in 45%, no better than chance, and Haiku in 70%.
- The walker is harder. Opus was right in 78% (90% on pairs 4 δ or more apart, 62% on pairs 1 to 2 δ apart), Sonnet
  in 62% and Haiku in 66%.
- The order sways Claude only a little: it chose the first clip in 47% to 57% of answers. Opus gave the same choice in
  both orders for 57 of 60 point mass pairs and 52 of 60 walker pairs.
- Bigger is not always better. Haiku beat Opus on the point mass (90% against 81%) at under a twentieth of the cost,
  but Opus was clearly the best on the walker.

## What this means for the judge that the method assumes (A2)

- The simulated judge is right with one probability p, the same for every pair, and independently every time it is
  asked. Real judges differ from it in two ways.
- How often Claude is right depends on how different the clips are: close to always when they are far apart, close to
  chance when they are near. A single p hides this.
- Asked the same question again, Claude mostly gives the same answer: Opus in 16 of 16 and 15 of 16 repeats. A judge
  as A2 describes it, right 80% of the time, would repeat itself only about 68% of the time. So M = 4 answers to the
  same question carry little more than one answer's worth of information, and the confidence c that the method
  computes from them would be too high.
- Its mistakes are steady, not noise. Even where both orders agreed, Opus was wrong about 10 of 57 point mass pairs
  and 9 of 52 walker pairs. Asking again does not fix those.
- Opus, at 78% to 81%, is a little below the 85% that the short runs assumed. The controls showed that the method
  helped on the point mass with p = 0.85. Whether it still helps with a real judge that repeats itself is untested.

## Cost and time

- Claude: Opus cost about $19 per 1,000 questions, Sonnet about $9 and Haiku about $0.70. A question took 2 to 5
  seconds in the median. The short controls asked the judge 18 to 161 times per run, so one run judged by Opus would
  cost a few dollars at these prices.
- The local models cost nothing per question and took 1.5 seconds, but they need the GPU that training uses.

## Problems on the way

- The reply reader refused replies with a blank line between the "CHOICE" line and the "REASON" line, which Sonnet
  often writes. Nine of Sonnet's replies were refused, costing 7 extra calls. The reader now takes them, and every
  kept reply was read again, so those answers count. The extra calls stay in the cost.
- Opus twice answered without the two lines it was asked for. Those 2 replies stay unreadable, and asking again
  gave readable answers.
- Claude through the CLI is not fully isolated. The CLI adds a line of its own, the date and the account's e-mail
  address to what the model sees. It has no setting for temperature or a seed, so the archived replies are the only
  record.
- The simulated judge shows the same numbers on both tasks because it draws from the same seed in the same order. Its
  78%, against the 85% it is set to, is chance: 94 of 120 where 102 were expected.

## What was not done

- No run of the method has had a real judge yet. Those final runs are not built and need a go-ahead.
- 60 pairs per task is small. The intervals count the two answers about a pair as two, so they are a little too
  narrow.
