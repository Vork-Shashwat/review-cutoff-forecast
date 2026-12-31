"""Figures 1 to 3 of the paper, drawn from the stored results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator, PercentFormatter

BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10, "axes.titlesize": 9.5, "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
}
PERCENT = PercentFormatter(1, 0)
DASHED = (0, (3, 3))


def load(folder):
    folder = Path(folder)
    return (pd.read_csv(folder / "losses.csv"), pd.read_csv(folder / "daily_values.csv"),
            json.loads((folder / "hypotheses.json").read_text()))


def error_bars(low, value, high):
    return [np.atleast_1d(value - low), np.atleast_1d(high - value)]


def save(fig, out_dir, name):
    fig.tight_layout(w_pad=2.5)
    for ending in ("pdf", "png"):
        fig.savefig(Path(out_dir) / f"{name}.{ending}", dpi=220)
    plt.close(fig)


def figure_1(practice, test, exact, out_dir):
    """Predicted and measured loss of the fixed cutoff under imposed errors and with an exact forecast."""
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), sharey=True)
    titles = (f"(a) Practice run, {len(practice[1])} days", f"(b) Test, {len(test[1])} days")
    for ax, (losses, _, results), at_one, title in zip(axes, (practice, test), exact, titles):
        fixed = losses[(losses.policy == "fixed cutoff") & (losses.theta != "forecast")]
        fixed = fixed.assign(theta=fixed.theta.astype(float),
                             same_days=[r["same_days"] for r in results["changed_benefits"].values()])
        fixed = fixed[["theta", "loss", "low", "high", "same_days"]]
        fixed.loc[len(losses)] = [1.0, at_one["loss"], at_one["low"], at_one["high"], at_one["predicted"]["same_days"]]
        fixed = fixed.sort_values("theta")
        ax.plot(*np.array(results["curve"]).T, color=BLUE, lw=2, label="Predicted from earlier days")
        ax.plot(fixed.theta, fixed.same_days, ls="none", marker="o", ms=12, mfc="none", mec=INK, mew=1.1,
                label="Predicted from the same days' benefits")
        ax.errorbar(fixed.theta, fixed.loss, error_bars(fixed.low, fixed.loss, fixed.high), fmt="o", ms=6,
                    color=ORANGE, mec="white", mew=1, elinewidth=1.5, label="Measured, 95% interval")
        ax.set(title=title, xlabel="Actual volume divided by forecast", xticks=fixed.theta, ylim=(0, 0.62))
        ax.yaxis.set_major_formatter(PERCENT)
    axes[0].set_ylabel("Share of value lost")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, out_dir, "figure_1")


def figure_2(test, out_dir):
    """Losses with the volume model's own forecast, on average and day by day."""
    losses, daily, _ = test
    own = losses[losses.theta == "forecast"].set_index("policy")
    learned = losses[losses.policy == "Q-learning"][["loss", "low", "high"]].mean()
    dynamic = losses[losses.policy == "dynamic programming"].iloc[0]
    bars = [("Dynamic programming\n(knows the volume)", dynamic), ("Updating cutoff", own.loc["updating cutoff"]),
            ("Q-learning", learned), ("Planned cutoff\n(Proposition 3)", own.loc["planned cutoff"]),
            ("Fixed cutoff", own.loc["fixed cutoff"])]

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": (1, 1.05)})
    for i, (_, r) in enumerate(bars):
        left.errorbar(r.loss, i, xerr=error_bars(r.low, r.loss, r.high), fmt="o", ms=6.5, color=BLUE,
                      mec="white", mew=1, elinewidth=1.5)
        left.text(r.high, i, f"  {r.loss:.1%}", va="center", fontsize=8)
    left.set(title="(a) Average loss, 95% interval", yticks=range(5), yticklabels=[name for name, _ in bars],
             xlim=(0, max(r.high for _, r in bars) * 1.24), ylim=(-0.6, 4.6), xlabel="Share of value lost")
    left.grid(axis="y", visible=False)
    left.xaxis.set_major_locator(MultipleLocator(0.02))
    left.xaxis.set_major_formatter(PERCENT)

    ratio = daily.actions / daily.forecast
    for policy, color, marker in (("fixed cutoff", ORANGE, "o"), ("updating cutoff", BLUE, "D")):
        right.scatter(ratio, 1 - daily[f"{policy}|forecast"] / daily.ranking, s=30, color=color, marker=marker,
                      edgecolor="white", linewidth=0.8, label=policy.capitalize(), zorder=3)
    right.axvline(1, 0, 0.8, color=GREY, lw=0.8, ls=DASHED)
    top = (1 - daily["fixed cutoff|forecast"] / daily.ranking).max()
    right.set(title="(b) Loss on each test day", xlabel="Actual volume divided by forecast", ylim=(-0.015, top * 1.22))
    right.yaxis.set_major_formatter(PERCENT)
    right.legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, out_dir, "figure_2")


def figure_3(test, out_dir):
    """Calibration of the risk scores."""
    points = np.array(test[2]["calibration"])
    ends = (0.001, 0.5)
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.plot(ends, ends, color=GREY, lw=0.8, ls=DASHED)
    ax.plot(*points.T, "o", ms=6.5, color=BLUE, mec="white", mew=1)
    ax.set(xlabel="Predicted fraud risk", ylabel="Observed fraud share", xscale="log", yscale="log", xlim=ends, ylim=ends)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator([0.001, 0.003, 0.01, 0.03, 0.1, 0.3]))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(FuncFormatter(lambda share, _: f"{100 * share:g}%"))
    save(fig, out_dir, "figure_3")


def draw_all(practice_dir, test_dir, out_dir, extra_checks="results/cards_extra_checks/extra_checks.json"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    practice, test = load(practice_dir), load(test_dir)
    checks = json.loads(Path(extra_checks).read_text())
    exact = [checks[run]["formula"]["exact"] for run in ("practice", "test")]
    figure_1(practice, test, exact, out_dir)
    figure_2(test, out_dir)
    figure_3(test, out_dir)
