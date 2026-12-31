"""Periods and the wider bound of the rolling test."""
import numpy as np

from review_cutoff import rolling_test, theory


def test_periods_cover_whole_weeks_without_overlap():
    parts = rolling_test.period_parts(np.arange(1, 183))
    evaluated = [p.index[p == "test"] for p in parts]
    assert [(e.min(), e.max()) for e in evaluated] == [(78, 98), (99, 119), (120, 140), (141, 161), (162, 182)]
    for p in parts:
        assert p.index[p == "train"].max() < p.index[p == "valid"].min() < p.index[p == "test"].min()
        assert (p == "valid").sum() == 28 and (p == "test").sum() == 21


def test_wider_bound_agrees_with_independent_draws_when_the_factor_is_one():
    benefits = theory.Benefits(np.random.default_rng(1).pareto(2.5, 50_000) * 10)
    for theta in (0.6, 1.0, 1.5):
        wider = rolling_test.wider_bound(benefits, [3000, 3500], 174, theta, factor=1)
        plain = theory.predicted_loss(benefits, [3000, 3500], 174, theta, finite_day=True)
        assert abs(wider - plain) < 0.0005


def test_wider_bound_grows_with_the_factor():
    benefits = theory.Benefits(np.random.default_rng(1).pareto(2.5, 50_000) * 10)
    bounds = [rolling_test.wider_bound(benefits, [3000], 150, 1.0, f) for f in (1, 2, 4)]
    assert bounds == sorted(bounds) and np.isclose(bounds[2], 2 * bounds[0], rtol=0.02)


def test_variance_factor_of_binomial_counts_is_near_one():
    counts = np.random.default_rng(2).binomial(3000, 0.05, 20_000)
    assert abs(rolling_test.variance_factor(counts, np.full(20_000, 0.05)) - 1) < 0.05
