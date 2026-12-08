# run_sensitivity.py: the epoch sensitivity check (design fixed on 2026-10-25, before any grid result existed).
#
# Purpose: the pilot's rule asked for 6 epochs, but the grid uses the pre-declared cap of 4. In the masked-sentence setting the
# joint method was still improving at epoch 4 while the masked baseline had levelled off. This check retrains exactly those two
# methods with 6 epochs (the rule's own answer) to show whether the cap changes the conclusion about joint against masked.
#
# Runs: masked and joint; masked-sentence setting; observation withholding at 0.5 and 0.7; seeds 0 to 4; 6 epochs.
# 20 runs, about 5 hours on the Mac CPU. Each run is evaluated exactly like the grid (the same run_one from docbias.py).
#
# It uses the frozen docbias.py unchanged and writes only to outputs_sensitivity/. It never writes to outputs/.
# It starts only when the main grid (all 720 runs) is finished, was made with the same code, data and environment, and no
# other pilot, grid, check or archive is running on outputs/.
#
# Commands, from the project's code folder:
#   python3 run_sensitivity.py status              what is done, what is left, and whether it is ready to run (trains nothing)
#   caffeinate -dimsu python3 run_sensitivity.py run [--hours H]
#                                                  the 20 runs; resumes where it stopped (the same command)
#   python3 run_sensitivity.py check               automatic checks, including one exact-repeat run (about 12 minutes)
#   python3 run_sensitivity.py compare             4-epoch grid results next to the 6-epoch results for the same runs
#
# Exit codes: 0 finished or time limit reached; 2 wrong command; 3 memory stop; 5 refused to start; 1 checks failed;
# 130 Control+C.
import os, sys, argparse, datetime, json, time, fcntl, errno
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEST_MODE = os.environ.get("DOCBIAS_TEST_MODE") == "1"
# The folders are fixed for real runs. Tests (DOCBIAS_TEST_MODE=1) may point them at folders named outputs_test*.
MAIN_OUT = Path(os.environ.get("SENS_MAIN_OUT", "outputs")) if TEST_MODE else Path("outputs")
SENS_OUT = Path(os.environ.get("SENS_OUT", "outputs_test_sensitivity")) if TEST_MODE else Path("outputs_sensitivity")
if TEST_MODE and not (MAIN_OUT.name.startswith("outputs_test") and SENS_OUT.name.startswith("outputs_test")):
    print("Test mode writes only to folders named outputs_test*."); sys.exit(2)
os.environ["OUT_DIR"] = str(SENS_OUT)          # must be set before docbias is imported: every docbias result path follows it
SENS_OUT.mkdir(exist_ok=True)

class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, text):
        for st in self.streams: st.write(text); st.flush()
    def flush(self):
        for st in self.streams: st.flush()

_COMMANDS = ["status", "run", "check", "compare"]
_cmd = next((a for a in sys.argv[1:] if a in _COMMANDS), "cli")
log = open(SENS_OUT / f"sensitivity_{_cmd}.log", "a")
sys.stdout = _Tee(sys.__stdout__, log)
sys.stderr = _Tee(sys.__stderr__, log)

p = argparse.ArgumentParser(description="Epoch sensitivity check for the documentation-bias project")
p.add_argument("command", choices=_COMMANDS)
p.add_argument("--hours", type=float, default=None, help="stop cleanly after the run in progress once this many hours have passed")
p.add_argument("--no-repeat", action="store_true", help="for check: skip the exact-repeat run")
p.add_argument("--epochs", type=int, default=None, help="tests only (DOCBIAS_TEST_MODE=1)")
args = p.parse_args()

os.environ["DOCBIAS_DEVICE"] = "cpu"           # the grid ran on the CPU with 8 threads; the sensitivity runs must match it
os.environ["DOCBIAS_THREADS"] = "8"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

print(f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} sensitivity {args.command} =====", flush=True)
if args.command == "run":
    print("REMINDER: keep the lid open and the Mac plugged in, and start with  caffeinate -dimsu python3 run_sensitivity.py run", flush=True)

import numpy as np, pandas as pd
import docbias as d

assert d.OUT_DIR.resolve() == SENS_OUT.resolve(), "docbias would write outside outputs_sensitivity"
if args.epochs is not None and not TEST_MODE:
    print("--epochs is for tests only. The epoch count comes from the pilot's rule."); sys.exit(2)

DESIGN = dict(setting="masked_sentences", mechanisms=[("observation", 0.5), ("observation", 0.7)],
              methods=["masked", "joint"], seeds=[0, 1, 2, 3, 4])
if TEST_MODE:
    # The test grid in docbias.py has only full text, random 0.5 and class withholding, masked and pu, seed 0.
    DESIGN = dict(setting="full_text", mechanisms=[("random", 0.5)], methods=["masked", "pu"], seeds=[0])
SENS_CONFIG = SENS_OUT / "sensitivity_config.json"
MAIN_CONFIG = MAIN_OUT / "results_config.json"
MAIN_RUNS = MAIN_OUT / "runs"

class Refused(Exception):
    pass

def sens_keys():
    return [(DESIGN["setting"], m, r, me, sd) for sd in DESIGN["seeds"] for m, r in DESIGN["mechanisms"] for me in DESIGN["methods"]]

def epochs_from_pilot():
    # The rule's own answer (needed_by_rule) from the pilot record in outputs/, which was 6. Never the cap.
    if TEST_MODE:
        return args.epochs or 2
    pj = MAIN_OUT / "pilot_epochs.json"
    if not pj.exists():
        raise Refused("outputs/pilot_epochs.json not found; run this from the project's code folder.")
    rec = json.loads(pj.read_text())
    if rec["needed_by_rule"] != 6 or rec["chosen"] != 4:
        raise Refused(f"the pilot record says needed {rec['needed_by_rule']}, chosen {rec['chosen']}; the sensitivity design assumes 6 and 4.")
    return rec["needed_by_rule"]

def main_finished():
    if not MAIN_RUNS.exists(): return set()
    return {q.stem for q in MAIN_RUNS.glob("*.json") if (MAIN_RUNS / (q.stem + ".npz")).exists()}

def check_main_grid(require_complete=True):
    # The sensitivity runs must use the same code, data and environment as the grid they are compared with, and come after it.
    if not MAIN_CONFIG.exists():
        raise Refused("outputs/results_config.json not found; run this from the project's code folder.")
    main = json.loads(MAIN_CONFIG.read_text())
    if main["settings"]["code"] != d.CODE_VERSION:
        raise Refused(f"docbias.py differs from the grid's ({main['settings']['code']} against {d.CODE_VERSION}). It must be the frozen file.")
    if main["settings"]["data"] != d.data_fingerprint():
        raise Refused("the data differs from the grid's (data fingerprint).")
    env = d.environment_record()
    if main["environment"] != env:
        diff = {k: (main["environment"].get(k), v) for k, v in env.items() if main["environment"].get(k) != v}
        raise Refused("the environment differs from the grid's (grid, now): " + json.dumps(diff) + ". Restore it first.")
    if require_complete:
        expected = [d.run_name(*k) for k in d.all_runs(d.GRID)]
        missing = [k for k in expected if k not in main_finished()]
        if missing:
            raise Refused(f"the main grid is not finished ({len(expected) - len(missing)} of {len(expected)} runs). The sensitivity check runs after it.")
    return main

_LOCKS = []
def lock(folder, what):
    fh = open(folder / ".run.lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            raise Refused(f"another process is running on {what}. Let it finish or stop it first.")
        raise Refused(f"{what} does not support file locking ({e}).")
    _LOCKS.append(fh)

def prepare(epochs):
    cfg = dict(design=DESIGN, epochs=int(epochs), settings=d.config_now(epochs)["settings"], environment=d.environment_record())
    cfg = json.loads(json.dumps(cfg))           # tuples become lists, so the comparison below is exact
    if SENS_CONFIG.exists():
        old = json.loads(SENS_CONFIG.read_text())
        if old != cfg:
            raise Refused("outputs_sensitivity/ holds runs made with a different design, code, data or environment. Nothing was moved; send the output.")
    else:
        d.atomic_write_text(SENS_CONFIG, json.dumps(cfg, indent=1))
    d.RUNS_DIR.mkdir(parents=True, exist_ok=True)

def remaining():
    done = set(d.finished_runs())
    return [k for k in sens_keys() if d.run_name(*k) not in done]

def status():
    keys = sens_keys(); left = remaining()
    fin = d.finished_runs()
    secs = pd.DataFrame(list(fin.values())).groupby("method")["seconds"].mean().to_dict() if fin else {}
    est = sum(secs.get(k[3], np.mean(list(secs.values()))) for k in left) / 3600 if secs and left else None
    print(f"sensitivity runs: {len(keys) - len(left)} of {len(keys)} done, {len(left)} left" + (f", about {est:.1f} hours left" if est else ""))
    print(f"main grid: {len(main_finished())} of {len(d.all_runs(d.GRID))} runs finished")
    try:                                         # the same conditions "run" checks, without training anything
        check_main_grid(require_complete=True); ep = epochs_from_pilot()
        print(f"ready to run: yes (same code, data and environment as the grid; {ep} epochs from the pilot's rule)")
    except Refused as e:
        print(f"ready to run: no ({e})")

def run(until):
    check_main_grid(require_complete=True)
    epochs = epochs_from_pilot()
    prepare(epochs)
    keys = remaining()
    print(f"{len(keys)} sensitivity runs remaining, {epochs} epochs", flush=True)
    enc = {DESIGN["setting"]: d.encode(d.text_of(DESIGN["setting"]), key=DESIGN["setting"])}
    for k in keys:
        if until and time.time() >= until:
            print("TIME LIMIT reached after the run in progress; stopping cleanly. The same command resumes here.", flush=True); return "time"
        t0 = time.time()
        d.run_one(*k, epochs, enc)
        d.rebuild_results_csv()
        print(f"finished {k} in {time.time() - t0:.0f}s | {len(remaining())} left | {d.memory_line()}", flush=True)
        d.free_memory()
    d.rebuild_results_csv()
    return "finished"

def run_checks(repeat=True):
    results = []
    def report(name, ok, detail=""):
        results.append(dict(check=name, passed=bool(ok), detail=detail)); print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""), flush=True)
    check_main_grid(require_complete=True)
    epochs = epochs_from_pilot()
    cfg = json.loads(SENS_CONFIG.read_text()) if SENS_CONFIG.exists() else {}
    report("runs were made with the pilot rule's epoch count and this design", cfg.get("epochs") == epochs and cfg.get("design") == json.loads(json.dumps(DESIGN)),
           f"epochs {cfg.get('epochs')}")
    fin = d.finished_runs(); expected = [d.run_name(*k) for k in sens_keys()]
    missing = [k for k in expected if k not in fin]
    report("every sensitivity run is finished", not missing, f"{len(expected) - len(missing)} of {len(expected)}")
    if missing: return results
    r = pd.DataFrame([fin[k] for k in expected])
    metric_cols = [c for c in r.columns if any(c.endswith(s) for s in ["_auroc", "_ap", "_f1", "_f1_valthr", "_valthr", "_brier", "_ece"])]
    vals = r[metric_cols].astype(float)
    report("every metric is between 0 and 1", bool((vals.isna() | ((vals >= 0) & (vals <= 1))).all().all()))
    allowed_nan = {c for c in r.columns if c.startswith(("pu_", "sel_", "obs_head_auroc")) or c.endswith("_meanpred")}
    bad = [c for c in r.columns if c not in allowed_nan and r[c].isna().any()]
    report("no missing value outside the method-specific columns", not bad, ", ".join(bad))
    joint = r["method"].str.startswith("joint")
    report("observation-head AUROC present for joint runs only", r.loc[joint, "obs_head_auroc"].notna().all() and r.loc[~joint, "obs_head_auroc"].isna().all())
    # The same data as the matching 4-epoch grid run: identical test and validation reports and the same withheld share.
    same = []
    for k in expected:
        main_json, main_npz = MAIN_RUNS / f"{k}.json", MAIN_RUNS / f"{k}.npz"
        a, b = np.load(d.RUNS_DIR / f"{k}.npz"), np.load(main_npz)
        same.append(np.array_equal(a["te"], b["te"]) and np.array_equal(a["va"], b["va"])
                    and json.loads(main_json.read_text())["frac_hidden_train"] == fin[k]["frac_hidden_train"])
    report("each run has the same test and validation reports and the same withheld labels as its 4-epoch grid run", all(same),
           f"{sum(same)} of {len(same)}")
    csv_rows = len(d.load_results()) if d.RESULTS_CSV.exists() else 0
    report("outputs_sensitivity/results.csv has one row per finished run", csv_rows == len(fin), f"{csv_rows} rows, {len(fin)} run files")
    if repeat:
        k = sens_keys()[0]; name = d.run_name(*k); saved = np.load(d.RUNS_DIR / f"{name}.npz")
        tr, va, te = d.make_split(k[4]); M = d.mask_for(k[1], k[2], k[4])
        ids, att = d.encode(d.text_of(k[0]), key=k[0])
        print(f"repeating {k} to check it gives identical predictions ...", flush=True)
        out = d.fit_predict(k[3], ids, att, d.Y, d.O, M, tr, te, va=va, seed=k[4], epochs=epochs, bs=d.BS, lr=d.LR, lam=d.LAM, log=lambda *_: None)
        report(f"exact repeat of {name}", np.array_equal(saved["P_te"], out["P_te"]) and np.array_equal(saved["P_va"], out["P_va"]))
    return results

def compare():
    # Descriptive table only: for each mechanism, finding and metric, the mean over seeds at 4 epochs (grid) and at 6 epochs
    # (this check), for masked and joint, and the joint-minus-masked difference at each. How to test and report it is decided
    # in the analysis, not here.
    fin = d.finished_runs(); expected = [d.run_name(*k) for k in sens_keys()]
    if any(k not in fin for k in expected):
        raise Refused("not every sensitivity run is finished yet.")
    six = pd.DataFrame([fin[k] for k in expected])
    four = pd.DataFrame([json.loads((MAIN_RUNS / f"{k}.json").read_text()) for k in expected])
    six["epochs"] = json.loads(SENS_CONFIG.read_text())["epochs"]
    four["epochs"] = json.loads(MAIN_CONFIG.read_text())["settings"]["epochs"]
    both = pd.concat([four, six])
    base, other = DESIGN["methods"]                # masked and joint: the difference is joint minus masked
    rows = []
    for (mech, rate), g in both.groupby(["mech", "rate"]):
        for f in d.FINDINGS:
            for m in ["auroc", "ap"]:
                col = f"{f}_{m}"
                piv = g.pivot_table(index="seed", columns=["epochs", "method"], values=col)
                row = dict(mech=mech, rate=rate, finding=f, metric=m)
                for ep in sorted(both["epochs"].unique()):
                    for me in DESIGN["methods"]:
                        row[f"{me}_{ep}ep"] = round(float(piv[(ep, me)].mean()), 4)
                    diff = piv[(ep, other)] - piv[(ep, base)]          # paired by seed
                    row[f"{other}_minus_{base}_{ep}ep"] = round(float(diff.mean()), 4)
                    row[f"{other}_minus_{base}_{ep}ep_per_seed"] = " ".join(f"{x:+.3f}" for x in diff.values)
                rows.append(row)
    table = pd.DataFrame(rows)
    d.atomic_write_text(SENS_OUT / "sensitivity_comparison.csv", table.to_csv(index=False))
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print(table.to_string(index=False))
    print(f"\nsaved to {SENS_OUT / 'sensitivity_comparison.csv'}")

try:
    if args.command == "status":
        status(); sys.exit(0)
    if args.command == "compare":
        compare(); sys.exit(0)
    lock(MAIN_OUT, "outputs/ (the main grid)")      # no training may run on outputs/ at the same time
    d.acquire_lock()                                 # nor a second sensitivity process
    if args.command == "run":
        until = time.time() + args.hours * 3600 if args.hours else None
        how = run(until)
        print(f"===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S} sensitivity run stopped: {how} =====", flush=True)
        if how == "finished":
            print("All sensitivity runs are done. Next: python3 run_sensitivity.py check, then compare.")
        sys.exit(0)
    if args.command == "check":
        res = run_checks(repeat=not args.no_repeat)
        ok = bool(res) and all(x["passed"] for x in res)
        d.atomic_write_text(SENS_OUT / "check_sensitivity.json", json.dumps(dict(passed=ok, repeat_run=not args.no_repeat, results=res, when=time.time()), indent=1))
        print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED: send the output.")
        sys.exit(0 if ok else 1)
except d.MemoryLimitExceeded as e:
    print(f"MEMORY STOP: {e}. The same command resumes.", flush=True); sys.exit(3)
except (Refused, d.NotReady) as e:
    print(f"NOT STARTED: {e}", flush=True); sys.exit(5)
except KeyboardInterrupt:
    print("STOPPED by Control+C. Every finished run is saved; the same command resumes.", flush=True); sys.exit(130)
