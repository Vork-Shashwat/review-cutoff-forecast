import itertools

import numpy as np
import pytest

from review_cutoff import policies
from review_cutoff.dynamic_programming import DynamicProgramming
from review_cutoff.q_learning import QLearning
from review_cutoff.theory import Benefits

B, VOLUME = 20, 400
rng = np.random.default_rng(3)
BENEFITS = Benefits(rng.pareto(2.5, 50_000) * 10 - 3)
PROFILE = policies.ArrivalProfile(rng.random(50_000))
DYNAMIC = DynamicProgramming(BENEFITS, B, 900)
LEARNED = QLearning(BENEFITS, B, np.array([350, 400, 450]), PROFILE, seed=1, episodes=2000)

REAL_TIME = {
    "fixed cutoff": lambda x, t: policies.fixed_cutoff(x, B, BENEFITS.Q(B / VOLUME)),
    "random review": lambda x, t: policies.random_review(x, B, VOLUME, np.random.default_rng(0)),
    "updating cutoff": lambda x, t: policies.updating_cutoff(x, t, B, VOLUME, BENEFITS, PROFILE, 40),
    "dynamic programming": lambda x, t: DYNAMIC(x),
    "Q-learning": lambda x, t: LEARNED(x, t),
}
ALL = {**REAL_TIME, "ranking": lambda x, t: policies.end_of_day_ranking(x, B)}


def random_day(n):
    benefits = rng.choice(BENEFITS.values, n) - (rng.random(n) < 0.3) * 5
    return benefits, np.sort(rng.random(n))


@pytest.mark.parametrize("name", ALL)
def test_capacity_is_kept_and_no_review_has_negative_benefit(name):
    for n in (B, 50, 400, 900):
        x, time = random_day(n)
        reviewed = ALL[name](x, time)
        assert reviewed.sum() <= B
        if name != "random review":
            assert (x[reviewed] > 0).all()


@pytest.mark.parametrize("name", REAL_TIME)
def test_real_time_policies_do_not_look_ahead(name):
    """If only the later part of the day changes, the earlier decisions stay the same."""
    for k in (1, 57, 200, 399):
        x, time = random_day(400)
        other_x, other_time = random_day(400)
        changed_x = np.r_[x[:k], other_x[k:]]
        changed_time = np.r_[time[:k], np.sort(time[k - 1] + (1 - time[k - 1]) * other_time[k:])]
        before = REAL_TIME[name](x, time)[:k]
        after = REAL_TIME[name](changed_x, changed_time)[:k]
        assert (before == after).all()


def test_ranking_is_the_best_possible_choice():
    x = rng.normal(size=9)
    subsets = (c for k in range(4) for c in itertools.combinations(range(9), k))
    best = max(x[list(c)].sum() for c in subsets)
    assert np.isclose(x[policies.end_of_day_ranking(x, 3)].sum(), best)


def test_dynamic_programming_matches_full_enumeration():
    values = np.array([0.0, 1.0, 2.0, 5.0])
    table = DynamicProgramming(Benefits(values), 2, 5).table

    def best_value(actions_left, reviews_left):
        if actions_left == 0 or reviews_left == 0:
            return 0
        skip = best_value(actions_left - 1, reviews_left)
        review = best_value(actions_left - 1, reviews_left - 1)
        return np.mean([max(skip, v + review) for v in values])

    for actions in range(6):
        for reviews in (1, 2):
            expected = best_value(actions, reviews) - best_value(actions, reviews - 1)
            assert np.isclose(table[actions, reviews], expected)


def test_dynamic_programming_is_the_best_real_time_policy():
    total = dict.fromkeys(REAL_TIME, 0)
    for _ in range(400):
        x, time = rng.choice(BENEFITS.values, VOLUME), np.sort(rng.random(VOLUME))
        for name, policy in REAL_TIME.items():
            total[name] += x[policy(x, time)].sum()
    assert max(total, key=total.get) == "dynamic programming"
    assert total["fixed cutoff"] < total["Q-learning"]
    assert total["fixed cutoff"] < total["updating cutoff"]
