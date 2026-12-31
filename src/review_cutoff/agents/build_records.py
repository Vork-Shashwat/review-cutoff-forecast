"""Build data/agents/*.csv from the public tau2-bench repository.

    python -m review_cutoff.agents.build_records PATH_TO_TAU2_BENCH OUT_DIR

The older agents are the runs stored in the repository. The newer agents are the standard
text entries of its leaderboard that offer run files for both domains; those files
(about 900 MB) are downloaded to OUT_DIR/runs. Agents are numbered in alphabetical order of
their names, which are listed in Appendix E of the paper. The leaderboard may have grown since.
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .records import read_runs

RUN_FILES = "https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions"
DOMAINS = ("retail", "airline")


def older_run_files(repo):
    """(agent, domain, path) for the runs stored in the repository."""
    for path in sorted((repo / "data/tau2/results/final").glob("*.json")):
        agent, domain = path.name.split("_")[:2]
        if domain in DOMAINS:
            yield agent, domain, path


def newer_run_files(repo, run_dir):
    """(agent, domain, path) for the leaderboard entries, downloaded if needed."""
    found = []
    for path in sorted((repo / "web/leaderboard/public/submissions").glob("*/submission.json")):
        entry, name = json.loads(path.read_text()), path.parent.name
        files = entry.get("trajectory_files") or {}
        is_text = entry.get("modality", "text") == "text"
        if "EXAMPLE" in name or not is_text or entry.get("submission_type") != "standard":
            continue
        if all(domain in files for domain in DOMAINS):
            found += [(name, domain, files[domain]) for domain in DOMAINS]

    def download(job):
        name, domain, file = job
        target = run_dir / f"{name}_{domain}.json"
        if not target.exists():
            part = target.with_suffix(".part")
            urllib.request.urlretrieve(f"{RUN_FILES}/{name}/trajectories/{file}", part)
            part.rename(target)
        return name.split("_")[0], domain, target

    run_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(download, found))


def build_table(files, databases, group):
    files = list(files)
    label = {name: f"{group}_{i}" for i, name in enumerate(sorted({f[0] for f in files}), 1)}
    rows = []
    for name, domain, path in files:
        rows += read_runs(path, domain, label[name], databases)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    databases = {d: json.loads((a.repo / f"data/tau2/domains/{d}/db.json").read_text()) for d in DOMAINS}
    a.out.mkdir(parents=True, exist_ok=True)
    for group, files in (("older", older_run_files(a.repo)), ("newer", newer_run_files(a.repo, a.out / "runs"))):
        table = build_table(files, databases, group)
        table.to_csv(a.out / f"{group}_agents.csv", index=False)
        print(f"{group}: {table.agent.nunique()} agents, {len(table)} actions")


if __name__ == "__main__":
    main()
