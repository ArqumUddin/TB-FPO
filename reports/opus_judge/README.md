# What Opus was asked during the walker runs

The method's twelve walker runs (levels 1 to 3, seeds 0 to 3) asked Opus 894 questions. They are all here.

- `answers.jsonl` has one line per question. `kind` is `compare` (which of two clips is closer to the wish;
  `answer` 0 means the first, 1 the second) or `grade` (how well one clip meets the wish, from 0 to 1). `prompt`
  names the question's text in `prompts.json`. `walking_score_of_shown` is the measured walking score of each clip
  shown, `reason` is Opus's own words, and `error` is set for the 6 questions lost while the internet was down,
  after which the run resumed from its last saved round.
- `sheets/levelR_seedS.jpg` holds every picture that run showed Opus, one strip per row, each with its row number
  and the questions it was shown in. A line's `rows` names the rows it showed, in the order shown.
- `prompts.json` has the full text of the two kinds of question, with the wish in it.
