# split_check.py: exploratory analysis of the saved test predictions (no training).
#
# Question: the joint model gives reports that do not mention a finding a higher predicted probability than reports that
# negate it. Is that extra uncertainty concentrated in unmentioned reports that contain a general normal statement (for
# example "no acute cardiopulmonary abnormality"), or in unmentioned reports that say nothing general either?
#
# Decided before running (2026-11-30): reported as a secondary, exploratory finding whatever it shows.
#
# Rule for a general normal statement: the blind manual review's judging protocol (notebook, Part 3), which counts
# "no acute cardiopulmonary abnormality", "no acute findings", "no acute disease", and "lungs are clear" for opacity as
# general statements that do not name the finding. Implemented with the audit's own patterns:
#   GENERIC_CHECK = cardiopulmonary | no acute (finding(s) | disease | abnormalit...)       for every finding
#   CLEAR_RE      = lung(s) are/is (grossly) clear | clear lungs                                for opacity only
#
# Runs: observation-dependent withholding at 0.5 and 0.7 (the primary mechanism), both text settings, all 9 methods,
# 5 seeds, all three findings. Groups of test reports, by NegBio state of the finding:
#   negated | not mentioned, with a general statement | not mentioned, without one
#
# Usage, from the project's code folder, when no training is running:
#     python3 split_check.py
# It imports docbias.py only to rebuild the report table in the same row order the runs used (importing does not change the
# file or its fingerprint). It reads outputs/runs/*.npz and writes only into analysis_outputs/split_check/.
import os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import docbias as d

OUT = Path(os.environ.get("ANALYSIS_OUT", "analysis_outputs")) / "split_check"
RUNS = Path(os.environ.get("RUNS_DIR_OVERRIDE", str(d.RUNS_DIR)))
SETTINGS = ["full_text", "masked_sentences"]
RATES = [0.5, 0.7]
SEEDS = [0, 1, 2, 3, 4]
METHODS = ["bce_neg", "masked", "pu", "selective", "negbio_weighted", "joint", "joint_weighted", "joint_shuffled", "joint_weighted_shuffled"]
N_TEST, N_TRAIN = 786, 3927 - 786 - 393

GENERIC_CHECK = re.compile(r"cardiopulmonary|no acute (?:findings?|disease|abnormalit)", re.I)
CLEAR_RE = re.compile(r"lungs? (?:are|is) (?:grossly )?clear|clear lungs", re.I)

def general_statement(texts, finding):
    g = texts.str.contains(GENERIC_CHECK)
    if finding == "opacity":
        g = g | texts.str.contains(CLEAR_RE)
    return g.to_numpy()

def corrected_ttest(diff):
    # Nadeau and Bengio (2003) corrected resampled t-test, as in analysis.py.
    diff = np.asarray(diff, float); J = len(diff); m = diff.mean(); s2 = diff.var(ddof=1)
    se = np.sqrt((1 / J + N_TEST / N_TRAIN) * s2)
    if se == 0: return m, m, m, (0.0 if m != 0 else 1.0)
    tc = stats.t.ppf(0.975, J - 1); t = m / se
    return m, m - tc * se, m + tc * se, float(2 * stats.t.sf(abs(t), J - 1))

def main():
    df = d.df; texts = df["text"]                                  # original text: the general statements are read from it
    OUT.mkdir(parents=True, exist_ok=True)

    # Sanity check against the preliminary report (Section 4.1): share of unmentioned reports with a whole-study normal
    # statement (41, 43 and 59 percent) and the number of unmentioned opacity reports saying the lungs are clear (912).
    print("Check against the preliminary report:")
    for f in d.FINDINGS:
        none = (df[f"a_{f}"] == "none").to_numpy()
        share = texts[none].str.contains(GENERIC_CHECK).mean()
        print(f"  {f}: {none.sum()} unmentioned reports, {share:.0%} with a whole-study normal statement")
    none_op = (df["a_opacity"] == "none").to_numpy()
    print(f"  opacity: {int(texts[none_op].str.contains(CLEAR_RE).sum())} unmentioned reports say the lungs are clear")

    rows = []
    for f_i, f in enumerate(d.FINDINGS):
        state = df[f"a_{f}"].to_numpy(); gen = general_statement(texts, f); y = d.Y[:, f_i]
        groups = {"negated": state == "neg",
                  "not mentioned, general statement": (state == "none") & gen,
                  "not mentioned, no general statement": (state == "none") & ~gen}
        for s in SETTINGS:
            for rate in RATES:
                for me in METHODS:
                    for seed in SEEDS:
                        name = d.run_name(s, "observation", rate, me, seed)
                        path = RUNS / f"{name}.npz"
                        if not path.exists():
                            sys.exit(f"missing {path}; run this from the project's code folder after the grid is complete.")
                        z = np.load(path); te = z["te"]; p = z["P_te"][:, f_i]
                        for g, mask in groups.items():
                            sel = mask[te]
                            rows.append(dict(finding=f, setting=s, rate=rate, method=me, seed=seed, group=g,
                                             n_reports=int(sel.sum()), n_positive=int(y[te][sel].sum()),
                                             mean_prediction=float(p[sel].mean()) if sel.any() else np.nan))
    long = pd.DataFrame(rows)
    long.to_csv(OUT / "split_check_per_seed.csv", index=False)

    summ = (long.groupby(["finding", "setting", "rate", "method", "group"])
                .agg(mean_prediction=("mean_prediction", "mean"), sd_over_seeds=("mean_prediction", "std"),
                     reports_per_seed=("n_reports", "mean"), positives_per_seed=("n_positive", "mean")).reset_index())
    summ.to_csv(OUT / "split_check_summary.csv", index=False)

    # Gap = mean prediction in each unmentioned group minus the negated group, per seed; then joint minus each reference
    # (masked loss: same model without the second head; shuffled control: same second head without the real signal).
    gaps = []
    piv = long.pivot_table(index=["finding", "setting", "rate", "method", "seed"], columns="group", values="mean_prediction").reset_index()
    for g in ["not mentioned, general statement", "not mentioned, no general statement"]:
        piv[f"gap: {g}"] = piv[g] - piv["negated"]
    for (f, s, rate), cell in piv.groupby(["finding", "setting", "rate"]):
        for g in ["not mentioned, general statement", "not mentioned, no general statement"]:
            col = f"gap: {g}"
            jv = cell[cell.method == "joint"].set_index("seed")[col]
            for ref in ["masked", "joint_shuffled"]:
                rv = cell[cell.method == ref].set_index("seed")[col]
                diff = (jv - rv.loc[jv.index]).to_numpy()
                m, lo, hi, p = corrected_ttest(diff)
                gaps.append(dict(finding=f, setting=s, rate=rate, group=g, comparison=f"joint minus {ref}",
                                 joint_gap=jv.mean(), reference_gap=rv.mean(), diff_mean=m, ci_low=lo, ci_high=hi, p=p,
                                 seeds_joint_larger=int((diff > 0).sum()),
                                 note="exploratory: unadjusted p-value, no significance claim"))
    gaps = pd.DataFrame(gaps); gaps.to_csv(OUT / "split_check_gap_comparisons.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        show = summ[(summ.finding == "pleural_effusion") & summ.method.isin(["masked", "joint", "joint_shuffled"])]
        print("\nPleural effusion, mean predicted probability by group (mean over 5 seeds):")
        print(show.pivot_table(index=["setting", "rate", "method"], columns="group", values="mean_prediction").to_string())
        print("\nReports and positives per seed in each group (pleural effusion, one method):")
        print(summ[(summ.finding == "pleural_effusion") & (summ.method == "masked") & (summ.setting == "full_text") & (summ.rate == 0.5)]
              [["group", "reports_per_seed", "positives_per_seed"]].to_string(index=False))
        print("\nGap comparisons (joint minus reference, pleural effusion):")
        print(gaps[gaps.finding == "pleural_effusion"][["setting", "rate", "group", "comparison", "joint_gap", "reference_gap",
                                                         "diff_mean", "ci_low", "ci_high", "seeds_joint_larger", "p"]].to_string(index=False))
    print(f"\nTables for all three findings are in {OUT}/")

if __name__ == "__main__":
    main()
