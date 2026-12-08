# analysis.py: tables, statistical tests and figures for the documentation-bias study.
#
# It only reads results. It never trains anything and never writes into outputs/ or outputs_sensitivity/.
# It does not import docbias.py, so it runs in seconds and cannot change the experiment code's fingerprint.
#
# Usage, from the project's code folder:
#     python3 analysis.py
# Reads outputs/results.csv (the 720 grid runs) and, if it exists, outputs_sensitivity/results.csv (the 20 runs at 6 epochs).
# Writes everything into analysis_outputs/ (tables as .csv, figures as .png and .pdf).
#
# Analysis plan, fixed on 2026-11-30 before any comparison was looked at:
#   Main comparison (declared in the preliminary report): the proposed model (joint) against the four baselines (bce_neg,
#   masked, pu, selective) under observation-dependent withholding at 0.5 and 0.7, in both text settings, for pleural
#   effusion, on AUROC and average precision. That is 4 x 2 x 2 x 2 = 32 comparisons.
#   Each comparison is the difference joint minus baseline within each seed (same split and same hidden labels), averaged
#   over the 5 seeds, tested with the corrected resampled t-test of Nadeau and Bengio (2003), which accounts for the overlap
#   between the training sets of different random splits. The 32 p-values are adjusted with the Holm method, which keeps the
#   chance of even one false positive among the 32 at 5 percent.
#   Everything else (opacity and cardiomegaly, the other mechanisms, the controls and the extension) is exploratory: the same
#   differences and intervals, with unadjusted p-values and no significance claims.
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

RESULTS = Path(os.environ.get("RESULTS_CSV", "outputs/results.csv"))
SENS_RESULTS = Path(os.environ.get("SENS_RESULTS_CSV", "outputs_sensitivity/results.csv"))
OUT = Path(os.environ.get("ANALYSIS_OUT", "analysis_outputs"))

FINDINGS = ["pleural_effusion", "opacity", "cardiomegaly"]
PRIMARY_FINDING = "pleural_effusion"
SETTINGS = ["full_text", "masked_sentences"]
SETTING_NAMES = {"full_text": "Full text", "masked_sentences": "Masked sentences"}
MECHS = [("observation", "0.5"), ("observation", "0.7"), ("random", "0.5"), ("class", "None"),
         ("assertion", "0.5"), ("assertion", "0.7"), ("label", "0.5"), ("label", "0.7")]
METHODS = ["bce_neg", "masked", "pu", "selective", "negbio_weighted", "joint", "joint_weighted", "joint_shuffled", "joint_weighted_shuffled"]
BASELINES = ["bce_neg", "masked", "pu", "selective"]
# Pairs compared in the exploratory part: (method, reference). The first four are the main comparison's pairs; the last three
# test the controls and the extension.
PAIRS = [("joint", b) for b in BASELINES] + [("joint", "joint_shuffled"), ("joint_weighted", "negbio_weighted"),
                                             ("joint_weighted", "joint_weighted_shuffled")]
RANK_METRICS = ["auroc", "ap"]                          # comparisons rest on these (decided 2026-10-24)
ALL_METRICS = ["auroc", "ap", "f1", "f1_valthr", "brier", "ece"]
SEEDS = [0, 1, 2, 3, 4]
# Split sizes, identical in every run (confirmed in the seed-0 review): 786 test and 393 validation of the 3,927 reports.
N_TEST, N_TRAIN = 786, 3927 - 786 - 393                 # 2,748 training reports
ALPHA = 0.05

def load(path):
    # The rate of the "class" mechanism is the text "None" and must stay text; round_trip keeps every digit exact.
    r = pd.read_csv(path, dtype={"rate": str}, keep_default_na=False, na_values=[""], float_precision="round_trip")
    r["rate"] = r["rate"].astype(str)
    return r

def corrected_ttest(d, n_test=N_TEST, n_train=N_TRAIN):
    # Nadeau and Bengio (2003), corrected resampled t-test. d holds one paired difference per seed. The usual variance of the
    # mean, s^2 / J, assumes independent seeds; random splits share most of their training reports, so the variance is
    # inflated to (1/J + n_test/n_train) * s^2. Returns the mean difference, its 95% interval and the two-sided p-value.
    d = np.asarray(d, dtype=float); J = len(d); m = float(d.mean())
    s2 = float(d.var(ddof=1)) if J > 1 else 0.0
    se = np.sqrt((1.0 / J + n_test / n_train) * s2)
    if se == 0:
        return m, m, m, (0.0 if m != 0 else 1.0)
    t = m / se; tc = stats.t.ppf(1 - ALPHA / 2, J - 1)
    return m, m - tc * se, m + tc * se, float(2 * stats.t.sf(abs(t), J - 1))

def holm(p):
    # Holm (1979) step-down adjustment: sort the p-values, multiply the i-th smallest by (n - i), keep the sequence
    # non-decreasing, cap at 1. A comparison is significant when its adjusted p-value is below 0.05.
    p = np.asarray(p, dtype=float); n = len(p); order = np.argsort(p)
    adj = np.empty(n); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * p[i]); adj[i] = min(1.0, running)
    return adj

def paired(r, setting, mech, rate, finding, metric, a, b):
    # The per-seed values of method a and method b in one cell, matched by seed.
    cell = r[(r.setting == setting) & (r.mech == mech) & (r.rate == rate)]
    col = f"{finding}_{metric}"
    va = cell[cell.method == a].set_index("seed")[col]; vb = cell[cell.method == b].set_index("seed")[col]
    seeds = sorted(set(va.index) & set(vb.index))
    return va.loc[seeds].to_numpy(float), vb.loc[seeds].to_numpy(float), seeds

def compare_row(r, setting, mech, rate, finding, metric, a, b):
    xa, xb, seeds = paired(r, setting, mech, rate, finding, metric, a, b)
    d = xa - xb; m, lo, hi, p = corrected_ttest(d)
    return dict(setting=setting, mech=mech, rate=rate, finding=finding, metric=metric, method=a, reference=b, n_seeds=len(seeds),
                method_mean=xa.mean(), method_sd=xa.std(ddof=1), reference_mean=xb.mean(), reference_sd=xb.std(ddof=1),
                diff_mean=m, ci_low=lo, ci_high=hi, p=p, seeds_method_better=int((d > 0).sum()),
                diff_per_seed=" ".join(f"{x:+.3f}" for x in d))

def check_results(r):
    problems = []
    if len(r) != 720: problems.append(f"{len(r)} rows instead of 720")
    if r.duplicated(["setting", "mech", "rate", "method", "seed"]).any(): problems.append("duplicate runs")
    for (s, (m, rt), me, sd) in [(s, mr, me, sd) for s in SETTINGS for mr in MECHS for me in METHODS for sd in SEEDS]:
        if not ((r.setting == s) & (r.mech == m) & (r.rate == rt) & (r.method == me) & (r.seed == sd)).any():
            problems.append(f"missing {s} {m} {rt} {me} seed {sd}"); break
    if problems:
        sys.exit("results.csv is not the complete grid: " + "; ".join(problems))

# ----------------------------------------------------------------------------------------------------------------------------
def summary_table(r):
    # Mean and standard deviation over the 5 seeds for every cell, method, finding and metric.
    rows = []
    for (s, m, rt, me), g in r.groupby(["setting", "mech", "rate", "method"]):
        for f in FINDINGS:
            for met in ALL_METRICS:
                v = g[f"{f}_{met}"].astype(float)
                rows.append(dict(setting=s, mech=m, rate=rt, method=me, finding=f, metric=met, mean=v.mean(), sd=v.std(ddof=1), n=len(v)))
    return pd.DataFrame(rows)

def primary_table(r):
    rows = [compare_row(r, s, "observation", rt, PRIMARY_FINDING, met, "joint", b)
            for s in SETTINGS for rt in ["0.5", "0.7"] for met in RANK_METRICS for b in BASELINES]
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"]); t["significant_holm"] = t["p_holm"] < ALPHA
    return t

def exploratory_table(r):
    rows = []
    for s in SETTINGS:
        for m, rt in MECHS:
            for f in FINDINGS:
                for met in RANK_METRICS:
                    for a, b in PAIRS:
                        is_primary = (m == "observation" and f == PRIMARY_FINDING and b in BASELINES and a == "joint")
                        if not is_primary:
                            rows.append(compare_row(r, s, m, rt, f, met, a, b))
    t = pd.DataFrame(rows); t["note"] = "exploratory: unadjusted p-value, no significance claim"
    return t

def state_table(r):
    # Pleural effusion: mean predicted probability inside each NegBio state, averaged over seeds.
    cols = [f"{PRIMARY_FINDING}_{s}_meanpred" for s in ["pos", "neg", "unc", "none"]]
    return r.groupby(["setting", "mech", "rate", "method"])[cols].mean().reset_index()

def obs_head_table(r):
    j = r[r.method.str.startswith("joint")]
    return j.groupby(["setting", "mech", "rate", "method"])["obs_head_auroc"].agg(["mean", "std", "min", "max"]).reset_index()

def sensitivity_table(r, sr):
    # Joint minus masked at 4 epochs (grid) and at 6 epochs (sensitivity runs), same seeds, same test.
    rows = []
    for rt in ["0.5", "0.7"]:
        for f in FINDINGS:
            for met in RANK_METRICS:
                per_seed = {}
                for label, data in [("4 epochs (grid)", r), ("6 epochs (sensitivity)", sr)]:
                    row = compare_row(data, "masked_sentences", "observation", rt, f, met, "joint", "masked"); row["epochs"] = label
                    rows.append(row)
                    xa, xb, seeds = paired(data, "masked_sentences", "observation", rt, f, met, "joint", "masked")
                    per_seed[label] = pd.Series(xa - xb, index=seeds)
                # Change in the gap from 4 to 6 epochs, paired by seed: positive means joint closed part of its gap to masked.
                d4, d6 = per_seed["4 epochs (grid)"], per_seed["6 epochs (sensitivity)"]
                ch = (d6 - d4.loc[d6.index]).to_numpy(); m, lo, hi, p = corrected_ttest(ch)
                rows.append(dict(mech="observation", rate=rt, finding=f, metric=met, method="joint", reference="masked",
                                 epochs="change from 4 to 6 epochs", n_seeds=len(ch), diff_mean=m, ci_low=lo, ci_high=hi, p=p,
                                 seeds_method_better=int((ch > 0).sum()), diff_per_seed=" ".join(f"{x:+.3f}" for x in ch)))
    return pd.DataFrame(rows)


def mechanism_table(r):
    # What each mechanism actually hides, from the values saved with every PU run (identical for every method, because all
    # methods of a seed share the mask): the share of training labels hidden, and per finding the share of positive training
    # labels that stay visible. A mechanism that keeps almost every positive visible leaves little for any method to recover.
    pu = r[(r.method == "pu") & (r.setting == "full_text")]
    cols = ["frac_hidden_train"] + [f"pu_known_share_{f}" for f in FINDINGS]
    t = pu.groupby(["mech", "rate"])[cols].agg(["mean", "min", "max"])
    t.columns = [f"{c}_{s}" for c, s in t.columns]
    return t.reset_index().rename(columns=lambda c: c.replace("pu_known_share_", "visible_positive_share_"))

def pivot_tables(r):
    # One wide table per finding and metric: mean over seeds, one row per cell, one column per method (for the appendix).
    out = {}
    for f in FINDINGS:
        for met in ALL_METRICS:
            out[(f, met)] = r.groupby(["setting", "mech", "rate", "method"])[f"{f}_{met}"].mean().unstack("method")[METHODS].reset_index()
    return out

def direction_table(ex):
    # For each pair, across all cells of the exploratory table (8 mechanisms x 3 findings x 2 metrics, per setting): how many
    # differences are negative, and how many intervals lie entirely below or above zero. The cells share seeds and are
    # correlated, so these counts describe a pattern; they are not a test.
    rows = []
    for (a, b), g0 in ex.groupby(["method", "reference"]):
        for s, g in g0.groupby("setting"):
            rows.append(dict(method=a, reference=b, setting=s, cells=len(g), differences_below_zero=int((g.diff_mean < 0).sum()),
                             intervals_entirely_below_zero=int((g.ci_high < 0).sum()), intervals_entirely_above_zero=int((g.ci_low > 0).sum()),
                             median_difference=float(g.diff_mean.median())))
    return pd.DataFrame(rows)

# ----------------------------------------------------------------------------------------------------------------------------
# Figures: static images for the poster and the report. Two text settings are told apart by color AND marker shape, so
# the figures stay readable in grayscale and for color-blind readers. Colors: the first two slots of the reference
# categorical palette (blue #257de0, orange #f47230).
COLORS = {"full_text": "#257de0", "masked_sentences": "#f47230"}
MARKERS = {"full_text": "o", "masked_sentences": "s"}
METHOD_LABELS = {"bce_neg": "BCE (withheld = negative)", "masked": "Masked loss", "pu": "Positive-unlabeled",
                 "selective": "Selective loss", "negbio_weighted": "NegBio-weighted", "joint": "Joint (proposed)",
                 "joint_weighted": "Joint weighted (extension)", "joint_shuffled": "Joint, shuffled control",
                 "joint_weighted_shuffled": "Joint weighted, shuffled control"}
MECH_LABELS = {("observation", "0.5"): "Observation 0.5", ("observation", "0.7"): "Observation 0.7", ("random", "0.5"): "Random 0.5",
               ("class", "None"): "Class-dependent", ("assertion", "0.5"): "Assertion 0.5", ("assertion", "0.7"): "Assertion 0.7",
               ("label", "0.5"): "Label 0.5", ("label", "0.7"): "Label 0.7"}

def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#444444",
                             "ytick.color": "#444444", "axes.spines.top": False, "axes.spines.right": False})
        return plt
    except ImportError:
        print("matplotlib is not installed, so no figures were made. The tables are complete.")
        return None

def figure_all_mechanisms(r, finding, metric, path):
    # One panel per mechanism; one row per method; the dot is the mean over 5 seeds and the line spans the lowest to the
    # highest seed.
    plt = _plt()
    if plt is None: return
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), sharey=True, sharex=True)
    ys = np.arange(len(METHODS))[::-1]
    for ax, (m, rt) in zip(axes.ravel(), MECHS):
        for k, s in enumerate(SETTINGS):
            off = 0.17 if k == 0 else -0.17
            for y, me in zip(ys, METHODS):
                v = r[(r.setting == s) & (r.mech == m) & (r.rate == rt) & (r.method == me)][f"{finding}_{metric}"].astype(float)
                ax.plot([v.min(), v.max()], [y + off] * 2, color=COLORS[s], lw=1.5, solid_capstyle="round")
                ax.plot(v.mean(), y + off, MARKERS[s], color=COLORS[s], ms=5.5, mec="white", mew=0.8)
        ax.set_title(MECH_LABELS[(m, rt)], fontsize=9.5)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    axes[0, 0].set_yticks(ys); axes[0, 0].set_yticklabels([METHOD_LABELS[me] for me in METHODS])
    axes[1, 0].set_yticks(ys); axes[1, 0].set_yticklabels([METHOD_LABELS[me] for me in METHODS])
    name = {"ap": "Average precision", "auroc": "AUROC"}[metric]
    for ax in axes[1]: ax.set_xlabel(name)
    handles = [plt.Line2D([], [], color=COLORS[s], marker=MARKERS[s], lw=1.5, ms=5.5, label=SETTING_NAMES[s]) for s in SETTINGS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{finding.replace('_', ' ').capitalize()}: {name.lower()} on the test split, mean and range over 5 seeds",
                 y=1.04, fontsize=10.5)
    fig.tight_layout(); fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight"); fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def figure_primary(t, path):
    # The 32 main comparisons: joint minus each baseline with its corrected 95% interval. Filled markers are significant after
    # the Holm adjustment, hollow markers are not.
    plt = _plt()
    if plt is None: return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    labels = [f"{METHOD_LABELS[b]}, rate {rt}" for rt in ["0.5", "0.7"] for b in BASELINES]
    ys = np.arange(len(labels))[::-1]
    for ax, met in zip(axes, RANK_METRICS):
        for k, s in enumerate(SETTINGS):
            off = 0.17 if k == 0 else -0.17
            for y, (rt, b) in zip(ys, [(rt, b) for rt in ["0.5", "0.7"] for b in BASELINES]):
                row = t[(t.setting == s) & (t.rate == rt) & (t.metric == met) & (t.reference == b)].iloc[0]
                ax.plot([row.ci_low, row.ci_high], [y + off] * 2, color=COLORS[s], lw=1.5, solid_capstyle="round")
                ax.plot(row.diff_mean, y + off, MARKERS[s], ms=6, mew=1.4,
                        color=COLORS[s], mfc=COLORS[s] if row.significant_holm else "white")
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set_title({"ap": "Average precision", "auroc": "AUROC"}[met], fontsize=9.5)
        ax.set_xlabel("Joint minus baseline (95% interval)")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    axes[0].set_yticks(ys); axes[0].set_yticklabels(labels)
    handles = [plt.Line2D([], [], color=COLORS[s], marker=MARKERS[s], lw=1.5, ms=6, label=SETTING_NAMES[s]) for s in SETTINGS]
    handles += [plt.Line2D([], [], color="#666666", marker="o", lw=0, ms=6, label="Significant after Holm adjustment"),
                plt.Line2D([], [], color="#666666", marker="o", mfc="white", lw=0, ms=6, label="Not significant")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Pleural effusion, observation-dependent withholding: joint model against each baseline", y=1.12, fontsize=10.5)
    fig.tight_layout(); fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight"); fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def figure_control(ex, path):
    # Joint minus its shuffled control, for every mechanism and finding. The shuffled control has the same second head trained
    # on permuted targets, so this difference isolates the effect of the real NegBio observation signal.
    plt = _plt()
    if plt is None: return
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True)
    ys = np.arange(len(MECHS))[::-1]
    for i, met in enumerate(RANK_METRICS):
        for j, f in enumerate(FINDINGS):
            ax = axes[i, j]
            for k, s in enumerate(SETTINGS):
                off = 0.15 if k == 0 else -0.15
                for y, (m, rt) in zip(ys, MECHS):
                    row = ex[(ex.method == "joint") & (ex.reference == "joint_shuffled") & (ex.setting == s) & (ex.mech == m)
                             & (ex.rate == rt) & (ex.finding == f) & (ex.metric == met)].iloc[0]
                    ax.plot([row.ci_low, row.ci_high], [y + off] * 2, color=COLORS[s], lw=1.4, solid_capstyle="round")
                    ax.plot(row.diff_mean, y + off, MARKERS[s], color=COLORS[s], ms=5, mec="white", mew=0.8)
            ax.axvline(0, color="#666666", lw=0.8)
            ax.set_title(f"{f.replace('_', ' ').capitalize()}, {'AUROC' if met == 'auroc' else 'average precision'}", fontsize=9.5)
            ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
            if i == 1: ax.set_xlabel("Joint minus shuffled control (95% interval)")
        axes[i, 0].set_yticks(ys); axes[i, 0].set_yticklabels([MECH_LABELS[mr] for mr in MECHS])
    handles = [plt.Line2D([], [], color=COLORS[s], marker=MARKERS[s], lw=1.4, ms=5, label=SETTING_NAMES[s]) for s in SETTINGS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Effect of the real observation signal: joint model minus its shuffled control (exploratory, unadjusted)", y=1.04, fontsize=10.5)
    fig.tight_layout(); fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight"); fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def figure_states(r, path):
    # Pleural effusion, observation-dependent withholding at 0.5: mean predicted probability for test reports whose finding is
    # explicitly negated and for reports that do not mention it. Gray circles: negated; aqua diamonds: not mentioned.
    plt = _plt()
    if plt is None: return
    show = ["bce_neg", "masked", "pu", "selective", "negbio_weighted", "joint", "joint_shuffled"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    ys = np.arange(len(show))[::-1]
    for ax, s in zip(axes, SETTINGS):
        cell = r[(r.setting == s) & (r.mech == "observation") & (r.rate == "0.5")]
        for y, me in zip(ys, show):
            g = cell[cell.method == me]
            neg, none = g[f"{PRIMARY_FINDING}_neg_meanpred"].astype(float), g[f"{PRIMARY_FINDING}_none_meanpred"].astype(float)
            ax.plot([neg.mean(), none.mean()], [y, y], color="#cccccc", lw=1.2, zorder=1)
            ax.plot(neg.mean(), y, "o", color="#666666", ms=6, mec="white", mew=0.8, zorder=2)
            ax.plot(none.mean(), y, "D", color="#00b894", ms=6, mec="white", mew=0.8, zorder=2)
        ax.set_title(SETTING_NAMES[s], fontsize=9.5); ax.set_xlabel("Mean predicted probability of pleural effusion")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.set_xlim(left=0)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([METHOD_LABELS[me] for me in show])
    handles = [plt.Line2D([], [], color="#666666", marker="o", lw=0, ms=6, label="Finding explicitly negated"),
               plt.Line2D([], [], color="#00b894", marker="D", lw=0, ms=6, label="Finding not mentioned")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Pleural effusion, observation-dependent withholding at 0.5: predictions for negated and unmentioned reports", y=1.12, fontsize=10.5)
    fig.tight_layout(); fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight"); fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

# ----------------------------------------------------------------------------------------------------------------------------
def summarize(metric="ap", finding=PRIMARY_FINDING):
    # Kept for the notebook: mean over seeds of one metric, one row per cell and one column per method.
    r = load(RESULTS)
    return r.groupby(["setting", "mech", "rate", "method"])[f"{finding}_{metric}"].mean().round(3).unstack("method")

def main():
    if not RESULTS.exists():
        sys.exit(f"{RESULTS} not found. Run this from the project's code folder.")
    r = load(RESULTS); check_results(r)
    OUT.mkdir(exist_ok=True)
    summary_table(r).to_csv(OUT / "summary_by_method.csv", index=False)
    t = primary_table(r); t.to_csv(OUT / "primary_comparison.csv", index=False)
    ex = exploratory_table(r); ex.to_csv(OUT / "exploratory_comparisons.csv", index=False)
    direction_table(ex).to_csv(OUT / "exploratory_direction_counts.csv", index=False)
    mechanism_table(r).to_csv(OUT / "mechanism_what_is_hidden.csv", index=False)
    (OUT / "by_finding").mkdir(exist_ok=True)
    for (f, met), tab in pivot_tables(r).items():
        tab.to_csv(OUT / "by_finding" / f"{f}_{met}_mean_by_method.csv", index=False)
    state_table(r).to_csv(OUT / "pleural_effusion_mean_prediction_by_state.csv", index=False)
    obs_head_table(r).to_csv(OUT / "observation_head_auroc.csv", index=False)
    figure_primary(t, OUT / "fig_primary_comparison")
    figure_control(ex, OUT / "fig_joint_minus_shuffled_control")
    figure_states(r, OUT / "fig_pleural_effusion_negated_vs_not_mentioned")
    for f in FINDINGS:
        for met in RANK_METRICS:
            figure_all_mechanisms(r, f, met, OUT / f"fig_{f}_{met}_all_mechanisms")
    sens = None
    if SENS_RESULTS.exists():
        sr = load(SENS_RESULTS)
        if len(sr) == 20:
            sens = sensitivity_table(r, sr); sens.to_csv(OUT / "sensitivity_comparison.csv", index=False)
        else:
            print(f"{SENS_RESULTS} has {len(sr)} runs, not 20; the sensitivity table was skipped.")
    else:
        print(f"{SENS_RESULTS} not found; the sensitivity table was skipped.")
    json.dump(dict(results=str(RESULTS), n_runs=len(r), sensitivity=str(SENS_RESULTS) if sens is not None else None,
                   test="corrected resampled t-test (Nadeau and Bengio 2003)", n_test=N_TEST, n_train=N_TRAIN,
                   primary_adjustment="Holm over the 32 main comparisons", alpha=ALPHA),
              open(OUT / "analysis_settings.json", "w"), indent=1)

    show = t[["setting", "rate", "metric", "reference", "method_mean", "reference_mean", "diff_mean", "ci_low", "ci_high",
              "seeds_method_better", "p", "p_holm", "significant_holm"]].copy()
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print("\nMAIN COMPARISON: pleural effusion, observation-dependent withholding, joint minus each baseline")
        print(show.to_string(index=False))
        if sens is not None:
            print("\nSENSITIVITY: joint minus masked, masked sentences, at 4 and 6 epochs")
            print(sens[["rate", "finding", "metric", "epochs", "method_mean", "reference_mean", "diff_mean", "ci_low", "ci_high",
                        "seeds_method_better", "p"]].to_string(index=False))
    print(f"\nAll tables and figures are in {OUT}/")

if __name__ == "__main__":
    main()
