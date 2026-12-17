r"""
make_submission.py  --  Ranking CSVs (one per dataset) + review-priority lists
==============================================================================

ONE RULE FOR EVERY DATASET: rank the candidates of each image / ROI by the
critic score R = Σ_x p_θ (expected number of wrong pixels), smallest first.

Output (organisers' format): one CSV per dataset with the single column header
"file"; rows grouped by image / ROI, candidates listed from BEST to WORST.

Review priority: even the best candidate can be poor.  Images / ROIs are listed
for expert review by
        priority = R(best candidate) / median over the dataset of R(best candidate)
(> 1: more suspected errors than a typical image).  The critic maps show where.

Inputs:  <out>/fibsem/scores.csv, <out>/cryoet/scores.csv, <out>/placenta/scores.csv
Run:     python make_submission.py [--out outputs] [--dest submission]
"""

import argparse
from pathlib import Path

import pandas as pd

DATASETS = [("fibsem", "image_id", "fibsem_lamella"),
            ("cryoet", "roi", "cryoet_vesicle"),
            ("placenta", "roi", "placenta")]


def rank_and_write(df, group_col, name, dest):
    df = df.sort_values([group_col, "critic_R"], ascending=[True, True])
    df[["file"]].to_csv(dest / f"{name}_ranking.csv", index=False)
    best = df.groupby(group_col).first().reset_index()
    best["priority"] = best.critic_R / best.critic_R.median()
    best.sort_values("priority", ascending=False)[[group_col, "file", "critic_R", "priority"]] \
        .rename(columns={"file": "best_file"}).round(3).to_csv(dest / f"{name}_review_priority.csv", index=False)
    n = df.groupby(group_col).size()
    print(f"{name:16s} {len(n):4d} groups, {n.min()}-{n.max()} candidates each, {len(df)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--dest", default="submission")
    args = ap.parse_args()
    dest = Path(args.dest); dest.mkdir(parents=True, exist_ok=True)
    for sub, group_col, name in DATASETS:
        path = Path(args.out) / sub / "scores.csv"
        if path.exists():
            rank_and_write(pd.read_csv(path), group_col, name, dest)
        else:
            print(f"{name:16s} skipped ({path} not found)")


if __name__ == "__main__":
    main()
