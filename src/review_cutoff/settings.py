"""All settings of the card experiment in one place.

The values in the first block were fixed before the real transactions were opened,
so changing them would no longer test the three hypotheses of the paper.
"""

# Fixed in advance
REVIEW_SHARE = 0.05             # daily capacity B, as a share of the average training-day volume
CATCH_RATE = 0.92               # q: chance that a review stops the harm
REVIEW_COST = 4.0               # c: cost of one review
VOLUME_RATIOS = (0.6, 0.8, 1.25, 1.5, 2.0)    # theta: actual volume divided by forecast
SPLIT = (0.6, 0.2, 0.2)         # training, validation and test days, in time order
BOOTSTRAP_SAMPLES = 10_000
Q_LEARNING_SEEDS = 5
SEED = 20261227

MAX_GAP = 0.03                  # H1: predicted and measured loss differ by at most 3 points
MIN_RECOVERED = 0.50            # H2: updating recovers at least half of the loss
                                # H3: the 95% interval of the gain lies above zero

OTHER_SETTINGS = {
    "review_share": (0.01, 0.02, 0.10),
    "catch_rate": (0.80, 0.98),
    "review_cost": (2.0, 8.0),
    "amount_cap": (0.99,),      # amounts capped at this quantile of the training days
}

# Models
MIN_HISTORY = 14                # days needed before the first volume forecast
Q_LEARNING_EPISODES = 3000
