"""Read tau2-bench runs and list every completed action that involves money.

An action is a mistake if it is not in the benchmark's list of correct actions and the
run also ended in the wrong final state. Severity is the value of the order, items or
booking that the action touches.
"""
import json

ORDER_ACTIONS = {"cancel_pending_order", "modify_pending_order_payment", "modify_pending_order_address"}
ITEM_ACTIONS = {"modify_pending_order_items", "return_delivered_order_items", "exchange_delivered_order_items"}
BOOKING_ACTIONS = {"cancel_reservation", "update_reservation_flights", "update_reservation_baggages",
                   "update_reservation_passengers"}
MONEY_ACTIONS = ORDER_ACTIONS | ITEM_ACTIONS | BOOKING_ACTIONS | {"book_reservation", "send_certificate"}


def canonical(value):
    """Same form for arguments that differ only in order or number type."""
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return sorted((canonical(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(value, float) and value == int(value):
        return int(value)
    return value


def action_key(name, arguments):
    return name + json.dumps(canonical(arguments), sort_keys=True)


def money_at_stake(name, arguments, databases):
    """Amount in the action, or None if it cannot be found."""
    try:
        if name in ORDER_ACTIONS:
            order = databases["retail"]["orders"][arguments["order_id"]]
            return sum(item["price"] for item in order["items"])
        if name in ITEM_ACTIONS:
            items = list(databases["retail"]["orders"][arguments["order_id"]]["items"])
            total = 0
            for item_id in arguments["item_ids"]:
                item = next(i for i in items if i["item_id"] == item_id)
                items.remove(item)
                total += item["price"]
            return total
        if name == "send_certificate":
            return float(arguments["amount"])
        if name == "book_reservation":
            return sum(p["amount"] for p in arguments["payment_methods"])
        booking = databases["airline"]["reservations"][arguments["reservation_id"]]
        return sum(p["amount"] for p in booking["payment_history"])
    except (KeyError, StopIteration, TypeError, ValueError):
        return None


def tool_replies(messages):
    replies = {}
    for m in messages:
        for reply in [m] if m["role"] == "tool" else m.get("tool_messages") or []:
            replies[reply.get("id")] = reply
    return replies


def is_error(reply):
    return bool(reply.get("error")) or str(reply.get("content") or "").startswith("Error")


def actions_of_run(run, correct_actions, databases):
    """One row for each completed money action, with counts of what happened before it."""
    right_ending = ((run.get("reward_info") or {}).get("db_check") or {}).get("db_match")
    replies = tool_replies(run["messages"])
    count = {"calls": 0, "errors": 0, "writes": 0, "user_turns": 0, "user_chars": 0}
    for message in run["messages"]:
        if message["role"] == "user":
            count["user_turns"] += 1
            count["user_chars"] += len(message.get("content") or "")
        if message["role"] != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            name, arguments = call["name"], call["arguments"]
            failed = is_error(replies.get(call["id"], {}))
            if name in MONEY_ACTIONS and not failed:
                amount = money_at_stake(name, arguments, databases)
                if amount is not None and amount > 0:
                    off_list = action_key(name, arguments) not in correct_actions
                    items = arguments.get("item_ids") or arguments.get("flights") or []
                    yield {"run": run["id"], "trial": run.get("trial"), "tool": name, "amount": float(amount),
                           **count, "items": len(items), "off_list": int(off_list),
                           "mistake": int(off_list and right_ending is not True),
                           "end_known": right_ending is not None}
                count["writes"] += 1
            count["calls"] += 1
            count["errors"] += failed


def read_runs(path, domain, agent, databases):
    """All money actions of one agent in one domain ("retail" or "airline")."""
    with open(path) as f:
        data = json.load(f)
    correct = {}
    for task in data["tasks"]:
        actions = (task["evaluation_criteria"] or {}).get("actions") or []
        correct[str(task["id"])] = {action_key(a["name"], a["arguments"]) for a in actions}
    rows = []
    for run in data["simulations"]:
        task_id = str(run["task_id"])
        for action in actions_of_run(run, correct[task_id], databases):
            rows.append({"agent": agent, "domain": domain, "task": f"{domain}-{task_id}", **action})
    return rows
