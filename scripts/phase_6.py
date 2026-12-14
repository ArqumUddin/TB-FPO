"""Phase 6: runs the whole method on every task and rung, then its controls, then the sweep of the judge's accuracy."""

from tb_fpo import trials


def report(phase, found):
    from tb_fpo import ladder  # only to write the report. No training run needs it
    return ladder.report(phase, found)


if __name__ == "__main__":
    trials.main(__file__, __doc__, report)
