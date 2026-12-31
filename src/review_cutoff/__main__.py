"""Command line.  python -m review_cutoff COMMAND --help"""
import argparse
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(prog="review_cutoff", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text, results=None):
        p = commands.add_parser(name, help=text, description=text)
        p.add_argument("--work", type=Path, default=Path("work"), help="folder for prepared data and the model")
        if results:
            p.add_argument("--out", type=Path, default=Path(results), help="folder for the results")
        return p

    p = command("fake-data", "write an artificial transaction file")
    p.add_argument("csv", type=Path)
    p.add_argument("--mode", choices=("iid", "bursts", "drift"), default="iid")
    p.add_argument("--days", type=int, default=182)
    p.add_argument("--per-day", type=int, default=3200)
    p.add_argument("--seed", type=int, default=1)

    p = command("prepare", "check the transactions, split them by day and lock the test days")
    p.add_argument("csv", type=Path)
    command("train", "train the risk models")
    command("practice", "run the experiment on validation days", "my_results/cards_practice")
    command("test", "run the experiment on the locked test days", "my_results/cards_test")
    command("extra-checks", "run the exploratory checks", "my_results/cards_extra_checks")
    command("rolling-test", "repeat the experiment over five periods", "my_results/cards_rolling")
    p = command("extreme-losses", "simulate extreme daily losses (Appendix C)", "my_results/cards_practice")
    p.add_argument("--days", type=int, default=100_000)

    p = command("figures", "draw the figures of the paper from stored results", "my_results/figures")
    p.add_argument("--practice", type=Path, default=Path("results/cards_practice"))
    p.add_argument("--test", type=Path, default=Path("results/cards_test"))

    p = command("agents", "run the supporting test on agent records", "my_results/agents")
    p.add_argument("--data", type=Path, default=Path("data/agents"))
    p.add_argument("--leave-out", metavar="AGENT", help="practice: use this older agent as the evaluation day")
    return parser


def main():
    a = build_parser().parse_args()
    # imports are inside the branches because numba and scikit-learn load slowly
    if a.command == "fake-data":
        from .fake_data import make_transactions
        table = make_transactions(a.days, a.per_day, a.mode, seed=a.seed)
        table.to_csv(a.csv, index=False)
        print(f"{a.csv}: {len(table)} rows, fraud share {table.isFraud.mean():.4f}")
    elif a.command == "prepare":
        from .prepare_data import prepare
        prepare(a.csv, a.work)
    elif a.command == "train":
        from .risk_model import train
        train(a.work)
    elif a.command in ("practice", "test"):
        from .experiment import run
        run(a.work, a.out, on_test_days=a.command == "test")
    elif a.command == "extra-checks":
        from .extra_checks import run
        run(a.work, a.out)
    elif a.command == "rolling-test":
        from .rolling_test import run
        run(a.work, a.out)
    elif a.command == "extreme-losses":
        from .extreme_losses import run
        run(a.work, a.out, a.days)
    elif a.command == "figures":
        from .figures import draw_all
        draw_all(a.practice, a.test, a.out)
    elif a.command == "agents":
        from .agents.experiment import run
        run(a.data, a.out, a.leave_out)


if __name__ == "__main__":
    main()
