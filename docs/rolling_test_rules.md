# Rules of the rolling test

Written on 30 December 2026, before the rolling test was run on the card data. The main test had already been run and its results were known, so this test was added afterwards. It does not change the verdicts on H1, H2 and H3. Its purpose is to see how much the results depend on the choice of one test period.

## Periods

The file covers 182 days, which is exactly 26 weeks. Each period has training days, then 4 weeks for the estimates, then 3 weeks for the evaluation. The start of the evaluation moves forward by 3 weeks each time, and the training days are always all days before the estimation weeks.

| Period | Training weeks | Estimation weeks | Evaluation weeks | Evaluation days |
|---|---|---|---|---|
| 1 | 1-7 | 8-11 | 12-14 | 78-98 |
| 2 | 1-10 | 11-14 | 15-17 | 99-119 |
| 3 | 1-13 | 14-17 | 18-20 | 120-140 |
| 4 | 1-16 | 17-20 | 21-23 | 141-161 |
| 5 | 1-19 | 20-23 | 24-26 | 162-182 |

The evaluation weeks do not overlap. Days 78 to 127 were never evaluated in the paper. Days 128 to 146 were evaluated in the practice run and days 147 to 182 in the main test, so periods 3 to 5 partly use days whose results we had already seen.

## What stays the same

Models, features, calibration, forecast, policies, imposed ratios and settings are those of the main test, with the same code. The capacity is 5% of the average volume of the training days of the period. In every period the risk models and the volume model are trained again on the training days, and chosen on the estimation weeks. Nothing is tuned.

## What is reported for every period

1. Loss of the fixed cutoff at the five imposed ratios, with an exact forecast and with the real forecast, and the gap to Theorem 1(b).
2. Loss of the updating cutoff in the same cases, and the share recovered.
3. Gain of the planned cutoff over the fixed cutoff.
4. The variance factor of the number of actions above the cutoff, measured on the estimation weeks, and the loss that the wider bound predicts with it.
5. The fixed and the updating cutoff when the benefits come from the last 7 days in place of the estimation weeks.
6. The same losses at capacities of 1%, 2% and 10%.
7. Results with fraud labels, and predicted and observed fraud among the actions above the cutoff.

Over all 105 evaluation days, losses are one minus total value over total value of the ranking. Intervals resample whole weeks (15 of them).

## What we expect

- The formula stays within 3 points at all five ratios in the periods where risk changes little, and misses in the others. We expect a miss in at least two of the five periods.
- The updating cutoff recovers more than half of the loss in all five periods.
- With the real forecast, the updating cutoff loses less than the fixed cutoff in all five periods.
- With an exact forecast, the fixed cutoff loses more than the bound for independent draws in at least four periods.
- The wider bound, with the variance factor from the estimation weeks, comes closer to the measured loss with an exact forecast than the bound for independent draws, on average over the periods.
- Whether benefits from the last 7 days help on busy days is an open question. In the practice run they made busy days worse.

All periods are reported, whatever the outcome.
