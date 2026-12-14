"""A judge that looks: it puts strips before a vision-language model (Section 5.5 of the proposal).

Nothing in this repository can send a question. Every question is a paid call, so the function
that sends one has to be handed in, and that waits for Arqum's approval of a budget.
"""

import hashlib
import json
from pathlib import Path

from PIL import Image

from src.method.judge import Judge, Unreadable
from src.vlm import prompts


class NoBudget(RuntimeError):
    """There is no way to send a question."""


class CapReached(RuntimeError):
    """The number of questions that were allowed has been used up."""


class VLMJudge(Judge):
    """`send(text, images)` puts one question to the model and returns its reply as text.

    `cap` is the most questions ever sent under `archive`, comparisons and grades together. Every
    question gets a file there with its prompt, strips, answer and justification, or its error.
    One whose reply cannot be read is sent again, up to `tries` times in all. Every try is a paid
    call, so it counts against the cap and gets a file like any other.
    """

    def __init__(self, task, cap, archive, send=None, tries=1):
        if send is None:
            raise NoBudget("the VLM judge cannot send questions: every one is a paid call, and a budget has to be "
                           "approved by Arqum first (AGENT_INSTRUCTIONS.md, Section 2). Until then, use the "
                           "simulated judge")
        if tries < 1:
            raise ValueError(f"a question needs at least one try, not {tries} tries")
        super().__init__()
        self.task, self.cap, self.archive, self.send, self.tries = task, cap, Path(archive), send, tries
        self.archive.mkdir(parents=True, exist_ok=True)
        self.calls = self._asked()

    def _asked(self):
        return max((int(p.stem) for p in self.archive.glob("*.json")), default=0)

    def restore(self, state):
        # A run that goes back to an older state has still spent what it asked since.
        self.calls = max(state["calls"], self._asked())

    def compare(self, first, second):
        self._may_ask(first, second)
        return super().compare(first, second)

    def grade(self, clip):
        self._may_ask(clip)
        return super().grade(clip)

    def _may_ask(self, *clips):
        if any(clip.strip is None for clip in clips):
            raise ValueError("a clip has no strip for the VLM to look at")
        if self.calls >= self.cap:
            raise CapReached(f"all {self.cap} questions that were allowed have been asked")

    def _compare(self, first, second):
        return self._ask("compare", prompts.comparison(self.task), (first, second), prompts.read_choice)

    def _grade(self, clip):
        return self._ask("grade", prompts.grading(self.task), (clip,), prompts.read_grade)

    def _ask(self, kind, prompt, clips, read):
        for left in reversed(range(self.tries)):
            try:
                return self._try(kind, prompt, clips, read)
            except Unreadable:
                if not left:
                    raise
                # The first try was checked and counted by whoever asked.
                self._may_ask(*clips)
                self.calls += 1

    def _try(self, kind, prompt, clips, read):
        path = self.archive / f"{self.calls:06d}.json"
        # The utility is for scoring the verdicts later. It goes into the file and not to the model.
        entry = {"kind": kind, "prompt": prompt, "strips": [self._keep(clip.strip) for clip in clips],
                 "utility": [float(clip.utility) for clip in clips]}
        # On record before it is sent, so that a run stopped in between still knows it was asked.
        path.write_text(json.dumps(entry, indent=1))
        try:
            entry["reply"] = self.send(prompt, [clip.strip for clip in clips])
            entry["answer"], entry["reason"] = read(entry["reply"])
            return entry["answer"]
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            path.write_text(json.dumps(entry, indent=1))

    def _keep(self, strip):
        # Named by its content, as a label's strip is shown many times in a round.
        name = hashlib.sha256(repr(strip.shape).encode() + strip.tobytes()).hexdigest()[:16] + ".png"
        if not (self.archive / name).exists():
            Image.fromarray(strip).save(self.archive / name)
        return name
