"""The convergence measure of Section 4 of the instructions."""

import pytest

from tb_fpo.benchmark import convergence_index


def test_convergence_is_the_first_point_after_which_return_stays_within_two_percent():
    assert convergence_index([0, 500, 985, 990, 1000]) == 2


def test_a_dip_after_first_reaching_the_band_restarts_the_clock():
    assert convergence_index([0, 990, 700, 995, 1000]) == 3


def test_a_return_that_only_arrives_at_the_end_converges_at_the_last_point():
    assert convergence_index([0, 100, 200, 1000]) == 3


def test_the_band_is_measured_by_size_so_negative_returns_work():
    assert convergence_index([-500, -101, -100]) == 1


def test_no_evaluations_is_an_error():
    with pytest.raises(ValueError):
        convergence_index([])
