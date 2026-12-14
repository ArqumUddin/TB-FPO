"""Phase 4, first part: tries other numbers for the push, one at a time, and chooses one setting by a rule."""

from tb_fpo import push_sweep, trials

if __name__ == "__main__":
    trials.main(__file__, __doc__, push_sweep.report, push_sweep.rule)
