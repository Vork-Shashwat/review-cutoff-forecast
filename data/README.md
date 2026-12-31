# Data

## Card transactions (not included)

The main experiment uses `train_transaction.csv` from the Kaggle competition [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data). You need a Kaggle account and have to accept the competition rules, which is why the file is not in this folder. It is about 650 MB and has 590,540 rows.

## Agent records (included)

`agents/older_agents.csv` (3,368 actions of 4 agents) and `agents/newer_agents.csv` (6,727 actions of 9 agents) were built from public runs of [tau2-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research, which has an MIT licence. The agents handle customer requests in a test shop and a test airline. Appendix D of the paper lists their names, and here they are numbered in alphabetical order.

Each row is one completed action that moves money.

| Column | Meaning |
|---|---|
| `agent`, `domain`, `task`, `run`, `trial` | where the action comes from |
| `tool` | type of action |
| `amount` | value of the order, items or booking |
| `calls`, `errors`, `writes`, `user_turns`, `user_chars` | counts from the conversation before the action |
| `items` | number of items or flights in the action |
| `off_list` | 1 if the action is not in the benchmark's list of correct actions |
| `mistake` | 1 if it is off the list and the run ended in the wrong state |
| `end_known` | whether the benchmark recorded the final state |

To build the files again, download the tau2-bench repository and run

```
python -m review_cutoff.agents.build_records path/to/tau2-bench my_data
```

This downloads about 900 MB of run files. The public leaderboard may have new entries by now, and they would be added.
