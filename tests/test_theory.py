import numpy as np

from review_cutoff import policies, theory

rng = np.random.default_rng(4)
BENEFITS = theory.Benefits(rng.pareto(2.5, 50_000) * 10 - 3)


def simulated_loss(source, n, B, cutoff, days):
    value = best = 0
    for _ in range(days):
        x = rng.choice(source.values, n)
        value += x[policies.fixed_cutoff(x, B, cutoff)].sum()
        best += x[policies.end_of_day_ranking(x, B)].sum()
    return 1 - value / best


def test_theorem_1():
    n, B = 4000, 200
    for theta in (0.6, 1.0, 1.5):
        measured = simulated_loss(BENEFITS, n, B, BENEFITS.Q(B * theta / n), days=300)
        large_day = theory.predicted_loss(BENEFITS, [n], B, theta)
        upper_bound = theory.predicted_loss(BENEFITS, [n], B, theta, finite_day=True)
        assert measured <= upper_bound + 0.004
        assert abs(measured - large_day) < (0.03 if theta == 1 else 0.006)


def test_corollary_3_when_the_benefits_change():
    n, B, theta = 4000, 200, 1.25
    new = theory.Benefits(0.8 * BENEFITS.values - 0.5)
    cutoff = BENEFITS.Q(B * theta / n)
    share = new.share_above(cutoff)
    assert 0.5 < share / (B * theta / n) < 0.95      # the old cutoff is now too high
    measured = simulated_loss(new, n, B, cutoff, days=400)
    predicted = 1 - theory.expected_reviews(n, share, B) * new.M(share) / (B * new.M(B / n))
    assert abs(measured - predicted) < 0.006


def test_expected_reviews():
    above = rng.binomial(300, 0.1, 400_000)
    assert abs(np.minimum(above, 30).mean() - theory.expected_reviews(300, 0.1, 30)) < 0.02


def test_best_planning_volume_solves_proposition_3():
    volumes = rng.uniform(154, 286, 4000)
    m = theory.best_planning_volume(BENEFITS, volumes, 10)
    cutoff, average = BENEFITS.Q(10 / m), BENEFITS.M(10 / m)
    quiet_side = cutoff * (volumes * (volumes < m)).mean()
    busy_side = (average - cutoff) * m * (volumes >= m).mean()
    assert abs(quiet_side / busy_side - 1) < 0.05
