# The judges, side by side

Every judge was asked about the same pairs, once in each order, and about a fixed sample of these questions a second time. An interval is the 95% one of Wilson. It counts the two answers about a pair as two, so it is a little too narrow. Accuracy leaves out pairs that did not get two readable answers.

## point_mass

60 pairs of 64 clips: 20 of 20 at 0 to 1, 20 of 20 at 1 to 2, 20 of 20 at 2 to 4, 0 of 20 at 4 and more. 16 questions are asked a second time.

| Quantity | simulated | coin | qwen3-vl-8b | gemma4-12b | claude-opus-5-5 | claude-sonnet-5-5 | claude-haiku-5-5 |
|---|---|---|---|---|---|---|---|
| Pairs answered in both orders | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 |
| Accuracy against the hidden utility, of answers | 78% (94 of 120), 70% to 85% | 44% (53 of 120), 36% to 53% | 50% (60 of 120), 41% to 59% | 50% (60 of 120), 41% to 59% | 81% (97 of 120), 73% to 87% | 82% (98 of 120), 74% to 88% | 90% (108 of 120), 83% to 94% |
| Agreement with itself, order swapped, of pairs | 67% (40 of 60), 54% to 77% | 42% (25 of 60), 30% to 54% | 0% (0 of 60), 0% to 6% | 0% (0 of 60), 0% to 6% | 95% (57 of 60), 86% to 98% | 83% (50 of 60), 72% to 91% | 93% (56 of 60), 84% to 97% |
| First clip chosen, of answers | 53% (64 of 120), 44% to 62% | 56% (67 of 120), 47% to 64% | 100% (120 of 120), 97% to 100% | 100% (120 of 120), 97% to 100% | 51% (61 of 120), 42% to 60% | 57% (68 of 120), 48% to 65% | 47% (56 of 120), 38% to 56% |
| Accuracy at distance 0 to 1, of answers | 80% (32 of 40), 65% to 90% | 40% (16 of 40), 26% to 55% | 50% (20 of 40), 35% to 65% | 50% (20 of 40), 35% to 65% | 42% (17 of 40), 29% to 58% | 45% (18 of 40), 31% to 60% | 70% (28 of 40), 55% to 82% |
| Accuracy at distance 1 to 2, of answers | 82% (33 of 40), 68% to 91% | 57% (23 of 40), 42% to 71% | 50% (20 of 40), 35% to 65% | 50% (20 of 40), 35% to 65% | 100% (40 of 40), 91% to 100% | 100% (40 of 40), 91% to 100% | 100% (40 of 40), 91% to 100% |
| Accuracy at distance 2 to 4, of answers | 72% (29 of 40), 57% to 84% | 35% (14 of 40), 22% to 50% | 50% (20 of 40), 35% to 65% | 50% (20 of 40), 35% to 65% | 100% (40 of 40), 91% to 100% | 100% (40 of 40), 91% to 100% | 100% (40 of 40), 91% to 100% |
| Accuracy at distance 4 and more, of answers | - | - | - | - | - | - | - |
| Same answer when asked again | 69% (11 of 16), 44% to 86% | 31% (5 of 16), 14% to 56% | 100% (16 of 16), 81% to 100% | 100% (16 of 16), 81% to 100% | 100% (16 of 16), 81% to 100% | 88% (14 of 16), 64% to 97% | 94% (15 of 16), 72% to 99% |
| Replies that could not be read, of calls | - | - | 0 of 136 | 0 of 136 | 2 of 138 | 0 of 143 | 0 of 136 |
| Calls that failed | - | - | 0 | 0 | 0 | 0 | 0 |
| Seconds per call, median (least to most) | - | - | 1.5 (0.7 to 61.1) | 1.4 (0.5 to 49.4) | 2.3 (1.5 to 8.0) | 1.5 (1.2 to 37.8) | 4.2 (2.7 to 8.3) |
| Tokens per call, in / out | - | - | 2,499 / 37 | 434 / 31 | 1,508 / 205 | 1,512 / 159 | 1,533 / 789 |
| Cost as reported | - | - | - | - | $2.06 in all, $14.95 per 1,000 calls | $0.9870 in all, $6.90 per 1,000 calls | $0.0918 in all, $0.6746 per 1,000 calls |
| GPU memory, MiB | - | - | 6,331 | 1,059 | - | - | - |
| Model that answered | - | - | qwen3-vl:8b-instruct 70e58e37beb1, ollama 0.40.22 | gemma4:12b 6114515d63c1, ollama 0.40.22 | claude-opus-5-5, claude 2.1.346 | claude-sonnet-5-5, claude 2.1.346 | claude-haiku-5-5, claude 2.1.346 |

### Drawbacks, as measured

- **simulated**: Swapping the two clips changed its choice in 20 of 60 pairs. Asked again, it gave the same answer in 11 of 16 questions. Its answers vary from one asking to the next.
- **coin**: Its accuracy, 44% (53 of 120), 36% to 53%, is not clearly above chance. At distance 0 to 1 it is not clearly above chance: 40% (16 of 40), 26% to 55%. At distance 1 to 2 it is not clearly above chance: 57% (23 of 40), 42% to 71%. At distance 2 to 4 it is not clearly above chance: 35% (14 of 40), 22% to 50%. Swapping the two clips changed its choice in 35 of 60 pairs. Asked again, it gave the same answer in 5 of 16 questions. Its answers vary from one asking to the next.
- **qwen3-vl-8b**: Its accuracy, 50% (60 of 120), 41% to 59%, is not clearly above chance. At distance 0 to 1 it is not clearly above chance: 50% (20 of 40), 35% to 65%. At distance 1 to 2 it is not clearly above chance: 50% (20 of 40), 35% to 65%. At distance 2 to 4 it is not clearly above chance: 50% (20 of 40), 35% to 65%. Swapping the two clips changed its choice in 60 of 60 pairs. It chose the clip shown first in 100% (120 of 120), 97% to 100% of its answers: the order sways it. Asked again, it gave the same answer in 16 of 16 questions. Its answers to one question are not independent, so M answers in one order count as one. A call took 1.5 seconds in the median, 0.4 hours for 1,000. The model held up to 6,331 MiB of GPU memory.
- **gemma4-12b**: Its accuracy, 50% (60 of 120), 41% to 59%, is not clearly above chance. At distance 0 to 1 it is not clearly above chance: 50% (20 of 40), 35% to 65%. At distance 1 to 2 it is not clearly above chance: 50% (20 of 40), 35% to 65%. At distance 2 to 4 it is not clearly above chance: 50% (20 of 40), 35% to 65%. Swapping the two clips changed its choice in 60 of 60 pairs. It chose the clip shown first in 100% (120 of 120), 97% to 100% of its answers: the order sways it. Asked again, it gave the same answer in 16 of 16 questions. Its answers to one question are not independent, so M answers in one order count as one. A call took 1.4 seconds in the median, 0.4 hours for 1,000. The model held up to 1,059 MiB of GPU memory.
- **claude-opus-5-5**: At distance 0 to 1 it is not clearly above chance: 42% (17 of 40), 29% to 58%. Swapping the two clips changed its choice in 3 of 60 pairs. Asked again, it gave the same answer in 16 of 16 questions. Its answers to one question are not independent, so M answers in one order count as one. 2 of 138 replies could not be read. A call took 2.3 seconds in the median, 0.6 hours for 1,000. Its 138 calls cost $2.06 as reported.
- **claude-sonnet-5-5**: At distance 0 to 1 it is not clearly above chance: 45% (18 of 40), 31% to 60%. Swapping the two clips changed its choice in 10 of 60 pairs. Asked again, it gave the same answer in 14 of 16 questions. Its answers vary from one asking to the next. A call took 1.5 seconds in the median, 0.4 hours for 1,000. Its 143 calls cost $0.9870 as reported.
- **claude-haiku-5-5**: Swapping the two clips changed its choice in 4 of 60 pairs. Asked again, it gave the same answer in 15 of 16 questions. Its answers vary from one asking to the next. A call took 4.2 seconds in the median, 1.2 hours for 1,000. Its 136 calls cost $0.0918 as reported.

## walker

60 pairs of 64 clips: 0 of 20 at 0 to 1, 20 of 20 at 1 to 2, 20 of 20 at 2 to 4, 20 of 20 at 4 and more. 16 questions are asked a second time.

| Quantity | simulated | coin | qwen3-vl-8b | gemma4-12b | claude-opus-5-5 | claude-sonnet-5-5 | claude-haiku-5-5 |
|---|---|---|---|---|---|---|---|
| Pairs answered in both orders | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 | 60 of 60 |
| Accuracy against the hidden utility, of answers | 78% (94 of 120), 70% to 85% | 44% (53 of 120), 36% to 53% | 50% (60 of 120), 41% to 59% | 52% (62 of 120), 43% to 60% | 78% (94 of 120), 70% to 85% | 62% (74 of 120), 53% to 70% | 66% (79 of 120), 57% to 74% |
| Agreement with itself, order swapped, of pairs | 67% (40 of 60), 54% to 77% | 42% (25 of 60), 30% to 54% | 0% (0 of 60), 0% to 6% | 7% (4 of 60), 3% to 16% | 87% (52 of 60), 76% to 93% | 70% (42 of 60), 57% to 80% | 68% (41 of 60), 56% to 79% |
| First clip chosen, of answers | 50% (60 of 120), 41% to 59% | 51% (61 of 120), 42% to 60% | 100% (120 of 120), 97% to 100% | 97% (116 of 120), 92% to 99% | 55% (66 of 120), 46% to 64% | 57% (68 of 120), 48% to 65% | 56% (67 of 120), 47% to 64% |
| Accuracy at distance 0 to 1, of answers | - | - | - | - | - | - | - |
| Accuracy at distance 1 to 2, of answers | 80% (32 of 40), 65% to 90% | 40% (16 of 40), 26% to 55% | 50% (20 of 40), 35% to 65% | 50% (20 of 40), 35% to 65% | 62% (25 of 40), 47% to 76% | 57% (23 of 40), 42% to 71% | 50% (20 of 40), 35% to 65% |
| Accuracy at distance 2 to 4, of answers | 82% (33 of 40), 68% to 91% | 57% (23 of 40), 42% to 71% | 50% (20 of 40), 35% to 65% | 55% (22 of 40), 40% to 69% | 82% (33 of 40), 68% to 91% | 60% (24 of 40), 45% to 74% | 72% (29 of 40), 57% to 84% |
| Accuracy at distance 4 and more, of answers | 72% (29 of 40), 57% to 84% | 35% (14 of 40), 22% to 50% | 50% (20 of 40), 35% to 65% | 50% (20 of 40), 35% to 65% | 90% (36 of 40), 77% to 96% | 68% (27 of 40), 52% to 80% | 75% (30 of 40), 60% to 86% |
| Same answer when asked again | 69% (11 of 16), 44% to 86% | 31% (5 of 16), 14% to 56% | 100% (16 of 16), 81% to 100% | 100% (16 of 16), 81% to 100% | 94% (15 of 16), 72% to 99% | 75% (12 of 16), 51% to 90% | 69% (11 of 16), 44% to 86% |
| Replies that could not be read, of calls | - | - | 0 of 136 | 0 of 136 | 0 of 136 | 0 of 136 | 0 of 136 |
| Calls that failed | - | - | 0 | 0 | 0 | 0 | 0 |
| Seconds per call, median (least to most) | - | - | 1.4 (0.5 to 1.9) | 1.5 (0.8 to 2.1) | 3.8 (2.6 to 8.0) | 2.4 (1.9 to 6.5) | 4.7 (3.0 to 7.3) |
| Tokens per call, in / out | - | - | 2,350 / 31 | 791 / 30 | 2,451 / 260 | 2,455 / 176 | 2,476 / 656 |
| Cost as reported | - | - | - | - | $3.11 in all, $22.86 per 1,000 calls | $1.44 in all, $10.61 per 1,000 calls | $0.1055 in all, $0.7755 per 1,000 calls |
| GPU memory, MiB | - | - | 6,331 | 1,059 | - | - | - |
| Model that answered | - | - | qwen3-vl:8b-instruct 70e58e37beb1, ollama 0.40.22 | gemma4:12b 6114515d63c1, ollama 0.40.22 | claude-opus-5-5, claude 2.1.346 | claude-sonnet-5-5, claude 2.1.346 | claude-haiku-5-5, claude 2.1.346 |

### Drawbacks, as measured

- **simulated**: Swapping the two clips changed its choice in 20 of 60 pairs. Asked again, it gave the same answer in 11 of 16 questions. Its answers vary from one asking to the next.
- **coin**: Its accuracy, 44% (53 of 120), 36% to 53%, is not clearly above chance. At distance 1 to 2 it is not clearly above chance: 40% (16 of 40), 26% to 55%. At distance 2 to 4 it is not clearly above chance: 57% (23 of 40), 42% to 71%. At distance 4 and more it is not clearly above chance: 35% (14 of 40), 22% to 50%. Swapping the two clips changed its choice in 35 of 60 pairs. Asked again, it gave the same answer in 5 of 16 questions. Its answers vary from one asking to the next.
- **qwen3-vl-8b**: Its accuracy, 50% (60 of 120), 41% to 59%, is not clearly above chance. At distance 1 to 2 it is not clearly above chance: 50% (20 of 40), 35% to 65%. At distance 2 to 4 it is not clearly above chance: 50% (20 of 40), 35% to 65%. At distance 4 and more it is not clearly above chance: 50% (20 of 40), 35% to 65%. Swapping the two clips changed its choice in 60 of 60 pairs. It chose the clip shown first in 100% (120 of 120), 97% to 100% of its answers: the order sways it. Asked again, it gave the same answer in 16 of 16 questions. Its answers to one question are not independent, so M answers in one order count as one. A call took 1.4 seconds in the median, 0.4 hours for 1,000. The model held up to 6,331 MiB of GPU memory.
- **gemma4-12b**: Its accuracy, 52% (62 of 120), 43% to 60%, is not clearly above chance. At distance 1 to 2 it is not clearly above chance: 50% (20 of 40), 35% to 65%. At distance 2 to 4 it is not clearly above chance: 55% (22 of 40), 40% to 69%. At distance 4 and more it is not clearly above chance: 50% (20 of 40), 35% to 65%. Swapping the two clips changed its choice in 56 of 60 pairs. It chose the clip shown first in 97% (116 of 120), 92% to 99% of its answers: the order sways it. Asked again, it gave the same answer in 16 of 16 questions. Its answers to one question are not independent, so M answers in one order count as one. A call took 1.5 seconds in the median, 0.4 hours for 1,000. The model held up to 1,059 MiB of GPU memory.
- **claude-opus-5-5**: At distance 1 to 2 it is not clearly above chance: 62% (25 of 40), 47% to 76%. Swapping the two clips changed its choice in 8 of 60 pairs. Asked again, it gave the same answer in 15 of 16 questions. Its answers vary from one asking to the next. A call took 3.8 seconds in the median, 1.1 hours for 1,000. Its 136 calls cost $3.11 as reported.
- **claude-sonnet-5-5**: At distance 1 to 2 it is not clearly above chance: 57% (23 of 40), 42% to 71%. At distance 2 to 4 it is not clearly above chance: 60% (24 of 40), 45% to 74%. Swapping the two clips changed its choice in 18 of 60 pairs. Asked again, it gave the same answer in 12 of 16 questions. Its answers vary from one asking to the next. A call took 2.4 seconds in the median, 0.7 hours for 1,000. Its 136 calls cost $1.44 as reported.
- **claude-haiku-5-5**: At distance 1 to 2 it is not clearly above chance: 50% (20 of 40), 35% to 65%. Swapping the two clips changed its choice in 19 of 60 pairs. Asked again, it gave the same answer in 11 of 16 questions. Its answers vary from one asking to the next. A call took 4.7 seconds in the median, 1.3 hours for 1,000. Its 136 calls cost $0.1055 as reported.

## Drawbacks that are not numbers

- Claude, through the CLI: it needs the owner's Claude login on this machine, and every question counts against that account's limits and sends the two images to Anthropic. Besides the question and our system prompt, the CLI gives the model a line of its own, the empty working folder, the operating system, the model's name, today's date, and a reminder that holds the account's e-mail address. It cannot be replayed exactly: the CLI has no setting for temperature or a seed, so the archived replies are the record. The full model name is pinned, but what stands behind it, and the CLI itself, can change; the CLI version and the models that answered are kept with every call.
- Local models, through Ollama: they need GPU memory on the one GPU that training uses, so they cannot run beside a run that fills it. The exact weights are named by their digest with every call; pulling the same tag again can bring other weights. The weights are compressed (their quantization is in the archive), and the model is smaller than the hosted ones.
- Simulated judges: not real judges. They know the hidden utility and are right with probability p, independently every time. They show what the check reads for a judge that A2 describes exactly.
