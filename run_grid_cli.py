# run_grid_cli.py
# Terminal commands for the long runs. All the experiment code is in docbias.py; this file only reads the command, sets the
# device and thread count, writes a log, and calls docbias. Run from the project's code folder.
#
#   python3 run_grid_cli.py status                      what is done, what is left, estimated hours
#   python3 run_grid_cli.py pilot      [--hours H]      the epoch pilot (item 3); resumes where it stopped
#   python3 run_grid_cli.py grid-seed0 [--hours H]      the grid for seed 0 only (item 13); resumes where it stopped
#   python3 run_grid_cli.py check      [--seeds 0]      automatic checks of finished runs, including two exact-repeat runs
#   python3 run_grid_cli.py approve-seed0 --note "..."  records that seed 0 passed the checks and the independent review
#   python3 run_grid_cli.py grid-rest  [--hours H]      seeds 1 to 4; refuses to start before approve-seed0
#   python3 run_grid_cli.py archive --reason "..."      moves every result file out of outputs/ (nothing is deleted)
# Options: --device cpu|cuda (default cpu), --threads N (default 8). Use the launcher run_long.sh for long sessions.
#
# Exit codes (the launcher uses them): 0 finished or time limit reached; 2 wrong command; 3 memory stop; 5 refused to start
# (for example a changed environment or a missing pilot); 1 checks failed; anything else is a crash.
import os, sys, argparse, datetime, json, time

class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for st in self.streams: st.write(text); st.flush()
    def flush(self):
        for st in self.streams: st.flush()

out_dir = os.environ.get("OUT_DIR", "outputs"); os.makedirs(out_dir, exist_ok=True)
_COMMANDS = ["status", "pilot", "grid-seed0", "grid-rest", "check", "approve-seed0", "archive"]
_VALUE_OPTIONS = {"--device", "--threads", "--hours", "--until", "--seeds", "--note", "--reason", "--limit", "--epochs"}
_cmd = next((a for i, a in enumerate(sys.argv[1:], 1) if a in _COMMANDS and sys.argv[i - 1] not in _VALUE_OPTIONS), "cli")
log = open(os.path.join(out_dir, f"long_run_{_cmd}.log"), "a")
sys.stdout = _Tee(sys.__stdout__, log)
sys.stderr = _Tee(sys.__stderr__, log)               # errors, tracebacks and command-line mistakes also go into the log (item 12)

p = argparse.ArgumentParser(description="Long runs for the documentation-bias project")
p.add_argument("command", choices=_COMMANDS)
p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
p.add_argument("--threads", type=int, default=8)
p.add_argument("--hours", type=float, default=None, help="stop cleanly after the run in progress once this many hours have passed")
p.add_argument("--until", type=float, default=None, help="(used by run_long.sh) stop time as seconds since 1970")
p.add_argument("--seeds", default="0", help="for check: comma-separated seeds, for example 0 or 1,2,3,4")
p.add_argument("--no-repeat", action="store_true", help="for check: skip the two exact-repeat runs")
p.add_argument("--note", default="", help="for approve-seed0: who reviewed seed 0 and what was checked")
p.add_argument("--reason", default="", help="for archive: why the results are being archived")
p.add_argument("--limit", type=int, default=None, help="tests only: stop after this many runs")
p.add_argument("--epochs", type=int, default=None, help="tests only (DOCBIAS_TEST_MODE=1): epochs instead of the pilot's count")
args = p.parse_args()

os.environ["DOCBIAS_DEVICE"] = args.device          # must be set before docbias is imported
os.environ["DOCBIAS_THREADS"] = str(args.threads)
os.environ.setdefault("HF_HUB_OFFLINE", "1")         # the model is stored on this computer; do not wait for the website

print(f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} {args.command} | device {args.device}, threads {args.threads} =====", flush=True)
if args.command in ("pilot", "grid-seed0", "grid-rest"):
    print("REMINDER: keep the lid open and the Mac plugged in, and start long sessions with  caffeinate -dimsu bash run_long.sh ...", flush=True)

import docbias as d

if args.epochs is not None and not d.TEST_MODE:
    print("--epochs is for tests only. The epoch count comes from the pilot."); sys.exit(2)
until = args.until if args.until else (time.time() + args.hours * 3600 if args.hours else None)
if until:
    print(f"time limit: stops cleanly after the run in progress at {datetime.datetime.fromtimestamp(until):%Y-%m-%d %H:%M}", flush=True)

def run_checks(seeds, repeat=True):
    import numpy as np, pandas as pd
    results = []
    def report(name, ok, detail=""):
        results.append(dict(check=name, passed=bool(ok), detail=detail)); print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""), flush=True)
    fin = d.finished_runs(); expected = [d.run_name(*k) for k in d.all_runs(d.GRID, seeds)]
    missing = [k for k in expected if k not in fin]
    report("every expected run is finished", not missing, f"{len(expected) - len(missing)} of {len(expected)}" + (f"; first missing {missing[:3]}" if missing else ""))
    if not fin:
        return results
    r = pd.DataFrame([fin[k] for k in expected if k in fin])
    metric_cols = [c for c in r.columns if any(c.endswith(s) for s in ["_auroc", "_ap", "_f1", "_f1_valthr", "_valthr", "_brier", "_ece"])]
    vals = r[metric_cols].astype(float)
    report("every metric is between 0 and 1", bool((vals.isna() | ((vals >= 0) & (vals <= 1))).all().all()))
    allowed_nan = {c for c in r.columns if c.startswith(("pu_", "sel_", "obs_head_auroc")) or c.endswith("_meanpred")}
    bad = [c for c in r.columns if c not in allowed_nan and r[c].isna().any()]
    report("no missing value outside the method-specific columns", not bad, ", ".join(bad))
    joint = r["method"].str.startswith("joint")
    report("observation-head AUROC present for joint methods only", r.loc[joint, "obs_head_auroc"].notna().all() and r.loc[~joint, "obs_head_auroc"].isna().all())
    pu, sel = r["method"] == "pu", r["method"] == "selective"
    if "pu" in d.GRID["methods"]:
        gam_ok = all(d.pu_row_for_prevalence(row[f"pu_prevalence_{f}"]) == row[f"pu_row_{f}"]
                     and d.pu_gamma_for_share(row[f"pu_known_share_{f}"], row[f"pu_row_{f}"]) == row[f"pu_gamma_{f}"]
                     and d.PU_ROWS[row[f"pu_row_{f}"]]["alpha"] == row[f"pu_alpha_{f}"] for _, row in r[pu].iterrows() for f in d.FINDINGS)
        report("positive-unlabeled row, gamma and alpha follow the rule for every run (item 5b)", bool(pu.any()) and gam_ok)
    if "selective" in d.GRID["methods"]:
        report("selective prior and ignored share saved for every run (item 6)", bool(sel.any()) and r.loc[sel, [f"sel_prior_{f}" for f in d.FINDINGS] + ["sel_ignored_share"]].notna().all().all())
        no_class_rule = (r.loc[sel, [f"sel_prior_{f}" for f in d.FINDINGS]] <= d.CSL_ETA).all(axis=1)
        share_ok = (r.loc[sel][no_class_rule]["sel_ignored_share"] - d.CSL_IGNORE_SHARE).abs().max() < 0.01 if no_class_rule.any() else True
        report("selective ignores 12.5 percent of withheld labels where no prior exceeds 0.5 (item 6)", bool(share_ok),
               f"ignored share {r.loc[sel, 'sel_ignored_share'].min():.3f} to {r.loc[sel, 'sel_ignored_share'].max():.3f}; priors up to {r.loc[sel, [f'sel_prior_{f}' for f in d.FINDINGS]].max().max():.3f}")
    same_mask = r.groupby(["seed", "mech", "rate"])["frac_hidden_train"].nunique().max() == 1
    report("the same mask for every method and setting within a seed and mechanism", bool(same_mask))
    csv_rows = len(d.load_results()) if d.RESULTS_CSV.exists() else 0
    report("results.csv has one row per finished run", csv_rows == len(fin), f"{csv_rows} rows, {len(fin)} run files")
    if repeat:
        epochs = d.chosen_epochs() if not d.TEST_MODE else (args.epochs or 1)
        picks = [k for k in d.all_runs(d.GRID, seeds) if d.run_name(*k) in fin]
        picks = [picks[0], next((k for k in picks if k[3] in ("pu", "selective")), picks[-1])]
        enc = {s: d.encode(d.text_of(s), key=s) for s in d.GRID["settings"]}
        for k in picks:
            name = d.run_name(*k); saved = np.load(d.RUNS_DIR / f"{name}.npz")
            tr, va, te = d.make_split(k[4]); M = d.mask_for(k[1], k[2], k[4]); ids, att = enc[k[0]]
            print(f"repeating {k} to check it gives identical predictions ...", flush=True)
            out = d.fit_predict(k[3], ids, att, d.Y, d.O, M, tr, te, va=va, seed=k[4], epochs=epochs, bs=d.BS, lr=d.LR, lam=d.LAM, log=lambda *_: None)
            report(f"exact repeat of {name}", np.array_equal(saved["P_te"], out["P_te"]) and np.array_equal(saved["P_va"], out["P_va"]))
    return results

try:
    if args.command in ("pilot", "grid-seed0", "grid-rest", "check", "archive"):
        d.acquire_lock()
    if args.command == "status":
        d.status(); sys.exit(0)
    if args.command == "archive":
        if not args.reason:
            print('Give a reason, for example: --reason "starting v20"'); sys.exit(2)
        d.archive_outputs(args.reason, include_logs=True); sys.exit(0)
    if args.command == "pilot":
        chosen = d.run_pilot(until=until); sys.exit(0)
    if args.command == "grid-seed0":
        how = d.run_grid([0], until=until, limit=args.limit, epochs=args.epochs)
        print(f"===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} grid-seed0 stopped: {how} =====", flush=True)
        if how == "finished":
            print("Seed 0 is complete. Next: python3 run_grid_cli.py check --seeds 0, then the independent review, then approve-seed0.")
        sys.exit(0)
    if args.command == "check":
        seeds = [int(s) for s in args.seeds.split(",")]
        res = run_checks(seeds, repeat=not args.no_repeat)
        ok = bool(res) and all(x["passed"] for x in res)
        d.atomic_write_text(d.OUT_DIR / f"check_seeds_{'_'.join(map(str, seeds))}.json", json.dumps(dict(passed=ok, repeat_runs=not args.no_repeat, results=res, when=time.time()), indent=1))
        print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED: do not continue; send the output.")
        sys.exit(0 if ok else 1)
    if args.command == "approve-seed0":
        chk = d.OUT_DIR / "check_seeds_0.json"
        c = json.loads(chk.read_text()) if chk.exists() else {}
        if not c.get("passed") or not c.get("repeat_runs"):
            print("NOT APPROVED: run  python3 run_grid_cli.py check --seeds 0  (with the repeat runs) first; it must pass."); sys.exit(5)
        if not args.note:
            print('NOT APPROVED: add --note "who reviewed seed 0 and what was checked".'); sys.exit(5)
        d.atomic_write_text(d.SEED0_APPROVAL, json.dumps(dict(note=args.note, when=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))
        print("Seed 0 approved. Seeds 1 to 4 can now run with grid-rest."); sys.exit(0)
    if args.command == "grid-rest":
        if not d.SEED0_APPROVAL.exists():
            print("NOT STARTED: seeds 1 to 4 run only after seed 0 has passed the checks and the review (approve-seed0)."); sys.exit(5)
        how = d.run_grid([1, 2, 3, 4], until=until, limit=args.limit, epochs=args.epochs)
        print(f"===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} grid-rest stopped: {how} =====", flush=True)
        sys.exit(0)
except d.MemoryLimitExceeded as e:
    print(f"MEMORY STOP: {e}", flush=True); sys.exit(3)
except d.NotReady as e:
    print(f"NOT STARTED: {e}", flush=True); sys.exit(5)
except KeyboardInterrupt:
    print("STOPPED by Control+C. Every finished run is saved; the same command resumes.", flush=True); sys.exit(130)
