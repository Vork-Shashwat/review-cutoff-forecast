from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from review_cutoff.agents.experiment import random_orders, train_risk_score
from review_cutoff.agents.records import action_key, actions_of_run


DATA = Path(__file__).parents[1] / "data" / "agents"
DATABASES = {"retail": {"orders": {"#1": {"items": [{"item_id": "a", "price": 10.0},
                                                      {"item_id": "b", "price": 5.5}]}}},
             "airline": {"reservations": {}}}


def make_run(right_ending, reply="ok"):
    call = {"id": "c1", "name": "return_delivered_order_items",
            "arguments": {"order_id": "#1", "item_ids": ["b", "a"]}}
    return {"id": "r1", "reward_info": {"db_check": {"db_match": right_ending}},
            "messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "tool_calls": [call]},
                         {"role": "tool", "id": "c1", "content": reply}]}


def test_the_order_of_arguments_does_not_matter():
    assert action_key("x", {"a": 1, "b": ["u", "v"]}) == action_key("x", {"b": ["v", "u"], "a": 1.0})


@pytest.mark.parametrize("on_list, right_ending, mistake", [
    (True, False, 0), (False, True, 0), (False, False, 1),
])
def test_a_mistake_is_off_the_list_and_ends_wrong(on_list, right_ending, mistake):
    correct = {action_key("return_delivered_order_items", {"order_id": "#1", "item_ids": ["a", "b"]})}
    row, = actions_of_run(make_run(right_ending), correct if on_list else set(), DATABASES)
    assert row["amount"] == 15.5 and row["user_turns"] == 1 and row["mistake"] == mistake


def test_rejected_calls_are_left_out():
    assert list(actions_of_run(make_run(False, "Error: no such order"), set(), DATABASES)) == []


def test_random_orders_keep_each_run_together():
    runs = pd.Series(["a", "a", "b", "c", "c", "c"])
    for order in random_orders(runs, 20, np.random.default_rng(0)):
        shuffled = runs.to_numpy()[order]
        assert sum(shuffled[1:] != shuffled[:-1]) == 2
        assert all((np.diff(order[shuffled == r]) == 1).all() for r in "ac")


def test_risk_score_separates_mistakes():
    older = pd.read_csv(DATA / "older_agents.csv")
    report, risk, _ = train_risk_score(older)
    assert report[report["chosen"]]["auc"] > 0.7
    assert abs(risk.mean() - older.mistake.mean()) < 0.01
