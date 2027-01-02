# Fixed and updating cutoffs for human review with uncertain volume

[![tests](https://github.com/Vork-Shashwat/review-cutoff-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/Vork-Shashwat/review-cutoff-forecast/actions/workflows/tests.yml)

**In short:** a fraud team can check only a fixed number of payments a day, and must decide on each one as it arrives. This project measures how much value a fixed risk cutoff loses when the day's volume is forecast wrongly, tests the formula on 590,540 real card transactions, and shows that a cutoff which updates itself during the day cuts the loss from 6.5% to 1.2%.

**Skills used:** Python, pandas, scikit-learn (logistic regression, gradient boosting), time-series volume forecasting, dynamic programming, Q-learning, bootstrap confidence intervals, hypotheses fixed before the test data were opened, and pytest.

Code and results for the paper *The Cost of a Fixed Cutoff in Real-Time Human Review with Uncertain Volume* by Shashwat Vishwakarma and Dr. Shubham Jaiswal (P.G.D.A.V. College, University of Delhi).

A review team can check only `B` payments a day, and each one has to be decided when it arrives. A simple rule is to review every payment whose expected benefit is above a cutoff. The cutoff depends on how many payments are expected that day, so a wrong forecast costs something. Even with a perfect forecast some value is lost, because the benefits shift over time and differ between days. This project works out how much the cutoff loses, tests the formula on 590,540 card transactions, and compares it with rules that correct themselves during the day.

## Results

Main test: 36 days that were locked until the code was final, with 174 reviews a day. The loss is the share of value lost compared with ranking the whole day afterwards.

| Policy | Loss with the real forecast | Loss with an exact forecast | Average loss with imposed errors |
|---|---|---|---|
| Fixed cutoff | 6.5% | 5.0% | 21.7% |
| Planned cutoff (allows for uncertain volume) | 4.6% | not run | not run |
| Q-learning (uses no forecast) | 2.9% | 2.9% | 2.9% |
| Updating cutoff | 1.2% | 1.3% | 1.5% |
| Dynamic programming (knows the true volume) | 1.0% | 1.0% | 1.0% |

The three hypotheses were fixed before the data were opened, and all three were met. The formula was within 2.4 percentage points of the measured loss at every imposed error (limit: 3). Updating the cutoff recovered 90% of the loss from the imposed errors (limit: 50%). The planned cutoff beat the fixed one by 1.8 points, with a 95% interval of 0.6 to 3.3.

### Limits

The fixed cutoff lost 5.0% even with an exact forecast, which the formula does not predict. Part of that loss is a shift in the benefits after the cutoff was set, and part is that the number of valuable transactions changes from day to day. A wider bound that allows for such changes was added after the test. It is loose, and it was exceeded in 5 of 20 later cases.

In the practice run the formula missed by up to 7.3 points, and at three other review capacities it missed the limit too. On a second data set, 10,095 recorded actions of software agents, it failed because the newer agents made fewer mistakes than the older ones that set the cutoff. Updating still recovered 72% there.

With actual fraud labels in place of predicted risk, the gain of updating over a fixed cutoff was 2.6 points and its interval just included zero.

### Five periods

The 36 test days cover only about five weeks, so the comparison was repeated over five periods with 105 days in total. This was planned after the main test, and only 50 of those days had not been evaluated before.

| Policy, real forecast, 105 days | Loss | 95% interval | Loss with fraud labels | 95% interval |
|---|---|---|---|---|
| Fixed cutoff | 7.8% | 5.7 to 9.8 | 8.1% | 6.4 to 9.8 |
| Planned cutoff | 6.4% | 5.1 to 7.8 | 6.7% | 5.5 to 7.9 |
| Updating cutoff | 1.5% | 1.3 to 1.8 | 1.6% | 0.6 to 2.5 |

Updating was better in every one of the 15 weeks. The formula did worse here: it was within 3 points in two of the five periods and missed by up to 9.1 points in the others.

![Predicted and measured loss](figures/figure_1.png)

## How the code is organised

```
src/review_cutoff/
    settings.py             all settings, with the ones fixed in advance marked
    prepare_data.py         step 1: check the file, split by day, lock the test days
    features.py             turn transactions into model inputs
    risk_model.py           step 2: fraud risk (logistic regression, gradient boosting)
    volume_model.py         daily volume forecast
    theory.py               the formulas of Theorem 1 and Proposition 3
    policies.py             ranking, fixed cutoff, random review, updating cutoff
    dynamic_programming.py  best policy when the volume is known
    q_learning.py           learned policy
    evaluation.py           scoring, bootstrap intervals, lock on the test days
    experiment.py           step 3: the three hypotheses
    extra_checks.py         exploratory checks
    rolling_test.py         the same test over five periods (added after the main test)
    fake_data.py            artificial data for trying things out
    figures.py              figures of the paper
    agents/                 second test, on records of software agents
tests/                      tests of the code
checks/                     simulations of the theorems, comparisons made from the stored results
data/                       agent records, and how to get the card data
docs/                       rules of the agent test and the rolling test, written before they were run
results/                    stored results behind the paper
figures/                    the figures of the paper
```

## Try it without any download

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test]"
python -m pytest

python -m review_cutoff fake-data fake.csv --days 80 --per-day 900
python -m review_cutoff prepare fake.csv
python -m review_cutoff train
python -m review_cutoff practice
python -m review_cutoff agents
python -m review_cutoff figures
python checks/check_theorems.py
python checks/check_wider_bound.py
python checks/check_stored_results.py
python checks/check_rolling_test.py
python checks/check_dependent_bound.py
```

New output goes to `my_results/`, so the stored results are never overwritten. `figures` draws the paper's figures from the stored results.

## Repeat the main experiment

Get `train_transaction.csv` as described in [data/README.md](data/README.md). Then:

```
pip install -r requirements.txt
python -m review_cutoff prepare path/to/train_transaction.csv
python -m review_cutoff train
python -m review_cutoff practice
python -m review_cutoff test
python -m review_cutoff extra-checks
python -m review_cutoff rolling-test
```

`test` opens the locked days. It writes the date and a fingerprint of the code, data and model to `test_opened.json`, and refuses to run again if any of them has changed. `rolling-test` repeats the comparison over five periods of the file, with the rules in [docs/rolling_test_rules.md](docs/rolling_test_rules.md).

## About the stored results

The files in `results/` come from the original run on 28 December 2026. That run used an earlier version of this code, and `results/cards_test/test_opened.json` holds the fingerprint of that version. The code was later split into clearer modules, and the columns and policies got the names used in the paper. The old and new code give the same numbers on two artificial data sets and on the agent records. The new code was run on the card data on 30 December 2026 for the five-period test in `results/cards_rolling/`. That run repeated the practice run and the main test, and the losses of the fixed cutoff agree with the stored ones to six decimals.

The card results used Python 3.13 with the versions in `requirements.txt`. The agent results used scikit-learn 1.10.0, numpy 2.5.3 and pandas 3.0.5. With the older versions some agent losses move by up to 0.6 points.

## Data and licence

The code has an MIT licence (see [LICENSE](LICENSE)).

The card transactions are not in this repository. The [competition rules](https://www.kaggle.com/c/ieee-fraud-detection/rules) allow academic use but not passing the data on, so everyone has to download the file from Kaggle. The files in `results/` hold only totals and averages, such as the number of transactions in a day or the value lost in a day. No single transaction is in them.

The agent records in `data/agents/` were made from tau2-bench, copyright 2025 Sierra Research, MIT licence ([copy](data/agents/LICENSE-tau2-bench.txt)).
