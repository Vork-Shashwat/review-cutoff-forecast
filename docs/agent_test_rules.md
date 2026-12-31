# Rules for the test on agent records

These rules were fixed on 28 December 2026, before any run of the newer agents was opened. The wording here is shorter than in the original note, but the rules are the same.

This is a supporting test. It was planned after the card results were known, does not replace the three hypotheses on card payments, and is reported whatever the outcome.

## Data

The four older agents are used for estimation. The nine newer agents are used for the test: all standard text entries of the public leaderboard whose run files for both domains could be downloaded that day.

An action is a completed step that changes an order or booking, or pays out money. Its severity is the value involved. A mistake is an action that is not in the benchmark's list of correct actions, in a run that also ended in the wrong final state.

## Method

- Risk score: logistic regression or gradient boosting, whichever has the lower Brier score when each older agent is left out in turn. The cases repeat between older and newer agents, and the paper has to say so.
- One newer agent counts as one day. The runs of a day are put in random order, and results are averaged over 200 orders. There is no real daily volume, so only imposed forecast errors can be tested.
- Catch rate 0.92 and review cost 4, as in the main study. Capacity is 5% of the older agents' average number of actions, with 10% and 20% as further results.
- The forecast weight of the updating cutoff is 25, which is a forecast error of 20%.
- The prediction is the bound of Theorem 1(a), because the capacity is small.
- Intervals come from 2,000 bootstrap samples of cases.

## Rules at 5% capacity

- A1: the predicted loss is within 3 points of the measured loss at each of the ratios 0.6, 0.8, 1.25, 1.5 and 2, totalled over the nine agents.
- A2: the updating cutoff recovers at least 50% of the fixed cutoff's loss, on average over the five ratios.
- A3: for equal errors of 20%, the side that Theorem 2 predicts to be worse is the side with the larger measured loss.

## What was known beforehand

A first design with separate cases for estimation and testing was dropped after practice on the older agents, because the risk score had no skill on new cases. In a second practice, each older agent was left out in turn. The average gaps at the five ratios were 3.1, 11.3, 3.4, 0.9 and 0.5 points, so A1 would have failed. The updating cutoff recovered 56% to 90%. No setting was changed after that. (The final code draws other random orders and gives gaps of 3.1, 11.6, 3.7, 1.9 and 1.0 points.)

## Outcome

A1 and A3 were not met. A2 was met: updating recovered 72% of the loss, with a 95% interval of 50% to 88%.
