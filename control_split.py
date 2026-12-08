# control_split.py: why the joint model scores below its shuffled control when the finding's sentences are removed.
# Exploratory, no training. Reads the saved test predictions of the grid runs.
#
# Decided before running (2026-12-01): reported in the final report's appendix whatever it shows. If it supports
# the explanation below, the poster's "The cause was not identified" is replaced by it.
#
# Explanation to check: the joint model raises its predicted probability for reports that do not mention the finding
# (the behaviour its mention head was built for). With the sentences removed, true cases get low probabilities, so
# raised unmentioned negatives outrank more of them, which lowers AUROC.
#
# Method: AUROC splits exactly into one part per group of negative test reports. If the negatives are divided by
# NegBio state into "ruled out", "not mentioned" and "other" (positive or uncertain state but label 0), then
#     AUROC = sum over groups of (share of negatives in the group) x (AUROC of all positives against that group only).
# The same test reports are used by the joint model and its control in each seed, so the shares are the same, and
#     joint AUROC - control AUROC = sum over groups of share x (difference within the group).
# Each term is that group's contribution to the gap. The explanation is supported if the "not mentioned" group gives
# the largest negative contribution in at least two thirds of the 24 masked-sentence cells (3 findings x 8 hiding
# settings). It is not supported if the "ruled out" group gives the largest negative contribution in most cells.
#
# Usage, from the project's code folder, when no training is running:
#     python3 control_split.py
# It imports docbias.py only to rebuild the report table in the order the runs used, reads outputs/runs/*.npz,
# and writes only into analysis_outputs/control_split/.
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import docbias as d

OUT = Path(os.environ.get("ANALYSIS_OUT", "analysis_outputs")) / "control_split"
RUNS = Path(os.environ.get("RUNS_DIR_OVERRIDE", str(d.RUNS_DIR)))
SETTINGS = ["full_text", "masked_sentences"]
MECHS = [("observation", 0.5), ("observation", 0.7), ("random", 0.5), ("class", None),
         ("assertion", 0.5), ("assertion", 0.7), ("label", 0.5), ("label", 0.7)]
SEEDS = [0, 1, 2, 3, 4]
PAIR = ("joint", "joint_shuffled")
GROUPS = ["ruled out", "not mentioned", "other"]
N_TEST, N_TRAIN = 786, 3927 - 786 - 393

def auroc(pos, neg):
    # Probability that a random positive scores above a random negative, ties counted as half (same as sklearn).
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def corrected_ttest(diff):
    # Nadeau and Bengio (2003) corrected resampled t-test, as in analysis.py.
    diff = np.asarray(diff, float); J = len(diff); m = diff.mean(); s2 = diff.var(ddof=1)
    se = np.sqrt((1 / J + N_TEST / N_TRAIN) * s2)
    if se == 0: return m, m, m
    tc = stats.t.ppf(0.975, J - 1)
    return m, m - tc * se, m + tc * se

def load(s, mech, rate, method, seed):
    path = RUNS / f"{d.run_name(s, mech, rate, method, seed)}.npz"
    if not path.exists():
        near = sorted(p.name for p in RUNS.glob(f"*{mech}*.npz"))[:5]
        sys.exit(f"missing {path}\nfiles for this hiding setting look like: {near}\nsend this message so the name can be fixed.")
    z = np.load(path)
    return z["te"], z["P_te"]

def main():
    df = d.df; OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f_i, f in enumerate(d.FINDINGS):
        state = df[f"a_{f}"].to_numpy(); y = d.Y[:, f_i]
        for s in SETTINGS:
            for mech, rate in MECHS:
                for seed in SEEDS:
                    for method in PAIR:
                        te, P = load(s, mech, rate, method, seed)
                        p, yt, st = P[:, f_i], y[te], state[te]
                        pos, negmask = p[yt == 1], yt == 0
                        groups = {"ruled out": negmask & (st == "neg"), "not mentioned": negmask & (st == "none")}
                        groups["other"] = negmask & ~groups["ruled out"] & ~groups["not mentioned"]
                        row = dict(finding=f, setting=s, mech=mech, rate=rate, seed=seed, method=method,
                                   auroc=auroc(pos, p[negmask]), n_pos=int(len(pos)), n_neg=int(negmask.sum()))
                        for g, m in groups.items():
                            row[f"share {g}"] = m.sum() / negmask.sum()
                            row[f"auroc vs {g}"] = auroc(pos, p[m])
                        rows.append(row)
    per = pd.DataFrame(rows); per.to_csv(OUT / "control_split_per_run.csv", index=False)

    # Check that the split is exact: shares x group AUROCs add up to the overall AUROC.
    recon = sum(per[f"share {g}"] * per[f"auroc vs {g}"].fillna(0) for g in GROUPS)
    print(f"Largest difference between overall AUROC and the sum of its parts: {np.abs(recon - per.auroc).max():.2e} (should be about 0)")

    comps = []
    key = ["finding", "setting", "mech", "rate"]
    for k, cell in per.groupby(key, dropna=False):
        j = cell[cell.method == PAIR[0]].set_index("seed").sort_index()
        c = cell[cell.method == PAIR[1]].set_index("seed").sort_index()
        out = dict(zip(key, k))
        tot = (j.auroc - c.auroc).to_numpy()
        out["total gap"], out["total ci low"], out["total ci high"] = corrected_ttest(tot)
        for g in GROUPS:
            contrib = (j[f"share {g}"] * (j[f"auroc vs {g}"] - c[f"auroc vs {g}"])).fillna(0).to_numpy()
            out[f"contribution {g}"] = contrib.mean()
            out[f"share {g}"] = j[f"share {g}"].mean()
            m, lo, hi = corrected_ttest((j[f"auroc vs {g}"] - c[f"auroc vs {g}"]).fillna(0).to_numpy())
            out[f"within-group gap {g}"], out[f"within-group ci low {g}"], out[f"within-group ci high {g}"] = m, lo, hi
        worst = min(GROUPS, key=lambda g: out[f"contribution {g}"])
        out["largest negative contributor"] = worst if out[f"contribution {worst}"] < 0 else "no negative contribution"
        comps.append(out)
    comps = pd.DataFrame(comps); comps.to_csv(OUT / "control_split_comparisons.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.4f}".format):
        for s in SETTINGS:
            sub = comps[comps.setting == s]
            print(f"\n{s}: joint minus shuffled control, AUROC, split by group of negative reports (mean over 5 seeds)")
            print(sub[key[:1] + key[2:] + ["total gap", "contribution ruled out", "contribution not mentioned", "contribution other",
                                           "share not mentioned", "largest negative contributor"]].to_string(index=False))
            counts = sub["largest negative contributor"].value_counts()
            print(f"Largest negative contributor across the {len(sub)} cells: " + ", ".join(f"{g} {counts.get(g, 0)}" for g in GROUPS + ["no negative contribution"]))
    m = comps[comps.setting == "masked_sentences"]
    n_none = int((m["largest negative contributor"] == "not mentioned").sum())
    n_neg = int((m["largest negative contributor"] == "ruled out").sum())
    verdict = ("supported" if n_none >= 16 else "not supported" if n_neg > len(m) / 2 else "unclear")
    print(f"\nRule decided before running: explanation {verdict} ('not mentioned' largest in {n_none} of {len(m)} masked-sentence cells; needs 16).")
    print(f"Tables are in {OUT}/")

if __name__ == "__main__":
    main()
