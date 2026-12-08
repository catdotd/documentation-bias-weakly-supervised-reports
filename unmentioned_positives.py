# unmentioned_positives.py: what each method predicted for the few test reports whose finding is labeled present (MeSH)
# but not mentioned in the report (NegBio state "not mentioned"). These are the only cases in Open-I of a finding that is
# present but undocumented, the situation the joint model was designed for. Exploratory and descriptive only: each
# report reaches a test split in only some seeds, so there are very few cases.
#
# For each case it prints the report text and its MeSH codes, and for each run in which the report was a test report
# (observation withholding at 0.5 and 0.7, both text settings, all 9 methods) the predicted probability and the share of
# the other unmentioned test reports (almost all truly negative) that the model ranked below it. A high share means the
# model ranked the undocumented finding above the true negatives, which is what the idea predicts the joint model would do.
#
# Usage, from the project's code folder, when no training is running:
#     python3 unmentioned_positives.py
# It imports docbias.py only to rebuild the report table in the order the runs used (importing does not change the file),
# reads outputs/runs/*.npz, and writes analysis_outputs/unmentioned_positives/*.csv. It trains nothing.
import os, sys, textwrap
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import docbias as d

OUT = Path(os.environ.get("ANALYSIS_OUT", "analysis_outputs")) / "unmentioned_positives"
RUNS = Path(os.environ.get("RUNS_DIR_OVERRIDE", str(d.RUNS_DIR)))
SETTINGS = ["full_text", "masked_sentences"]
RATES = [0.5, 0.7]
SEEDS = [0, 1, 2, 3, 4]
METHODS = ["bce_neg", "masked", "pu", "selective", "negbio_weighted", "joint", "joint_weighted", "joint_shuffled", "joint_weighted_shuffled"]

def main():
    df = d.df
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cases = [], []
    for f_i, f in enumerate(d.FINDINGS):
        state = df[f"a_{f}"].to_numpy(); y = d.Y[:, f_i]
        unmentioned = state == "none"
        for i in np.where(unmentioned & (y == 1))[0]:
            rid = df["report_id"].iloc[i] if "report_id" in df.columns else i
            mesh = df["mesh_all"].iloc[i] if "mesh_all" in df.columns else ""
            cases.append(dict(finding=f, row=int(i), report_id=rid, mesh=mesh, text=df["text"].iloc[i]))
            for s in SETTINGS:
                for rate in RATES:
                    for seed in SEEDS:
                        for me in METHODS:
                            path = RUNS / f"{d.run_name(s, 'observation', rate, me, seed)}.npz"
                            if not path.exists():
                                sys.exit(f"missing {path}; run this from the project's code folder after the grid is complete.")
                            z = np.load(path); te = z["te"]
                            pos = np.where(te == i)[0]
                            if len(pos) == 0:
                                continue                       # this report was not a test report in this seed
                            p = z["P_te"][:, f_i]; mine = float(p[pos[0]])
                            others = unmentioned[te].copy(); others[pos[0]] = False
                            rows.append(dict(finding=f, report_id=rid, setting=s, rate=rate, seed=seed, method=me,
                                             predicted=mine, share_of_unmentioned_ranked_below=float((p[others] < mine).mean()),
                                             unmentioned_test_reports=int(others.sum())))
    long = pd.DataFrame(rows)
    pd.DataFrame(cases).to_csv(OUT / "cases.csv", index=False)
    long.to_csv(OUT / "predictions_per_run.csv", index=False)

    print(f"\n{len(cases)} reports are labeled present but not mentioned:")
    for c in cases:
        print(f"\n--- {c['finding']}, report {c['report_id']}")
        if c["mesh"] != "": print(f"MeSH codes: {c['mesh']}")
        print(textwrap.fill(str(c["text"]), 110))
    if long.empty:
        print("\nNone of these reports was a test report in any seed, so no predictions exist for them."); return
    seen = long.groupby(["finding", "report_id"])["seed"].unique()
    print("\nSeeds in which each report was a test report:")
    for (f, rid), sd in seen.items(): print(f"  {f}, report {rid}: seeds {sorted(int(x) for x in sd)}")
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        for col, label in [("predicted", "Predicted probability"),
                           ("share_of_unmentioned_ranked_below", "Share of other unmentioned test reports ranked below it")]:
            t = long.pivot_table(index=["finding", "report_id", "setting", "rate", "seed"], columns="method", values=col)[METHODS]
            print(f"\n{label} (one row per run in which the report was a test report):")
            print(t.to_string())
    print(f"\nTables are in {OUT}/")

if __name__ == "__main__":
    main()
