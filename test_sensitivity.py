# test_sensitivity.py: tests of run_sensitivity.py on the tiny test grid (DOCBIAS_TEST_MODE=1). One command:
#     python3 test_sensitivity.py
# It first makes a tiny main grid in outputs_test_sens_main (4 runs, 1 epoch), then runs the sensitivity script against it.
# Safety: it works only in folders named outputs_test_sens* inside the code folder, deletes and recreates them at the start,
# and never touches outputs/ or outputs_sensitivity/.
import os, sys, json, time, shutil, signal, subprocess, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable
MAIN = "outputs_test_sens_main"
fails = []
def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f" | {detail}" if detail else ""), flush=True)
    if not ok: fails.append(name)

def env(**extra):
    e = dict(os.environ, DOCBIAS_TEST_MODE="1", HF_HUB_OFFLINE="1")
    e.setdefault("MODEL_NAME", "tiny-random"); e.setdefault("ALLOW_TINY_FOR_TESTS", "1")
    e.update(extra); return e

def grid(args, **extra):
    r = subprocess.run([PY, "run_grid_cli.py"] + args, cwd=HERE, env=env(OUT_DIR=MAIN, **extra), capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

def sens(folder, args, main=MAIN, **extra):
    r = subprocess.run([PY, "run_sensitivity.py"] + args, cwd=HERE, env=env(SENS_OUT=folder, SENS_MAIN_OUT=main, **extra), capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

def sens_popen(folder, args, main=MAIN, **extra):
    return subprocess.Popen([PY, "run_sensitivity.py"] + args, cwd=HERE, env=env(SENS_OUT=folder, SENS_MAIN_OUT=main, **extra),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

def finished(folder):
    rd = HERE / folder / "runs"
    return sorted(q.stem for q in rd.glob("*.json") if (rd / (q.stem + ".npz")).exists()) if rd.exists() else []

def tree_hash(folder):
    # Every result file of a folder (not the lock file or logs, which other test processes legitimately touch).
    h = hashlib.sha256()
    for q in sorted((HERE / folder).rglob("*")):
        if q.is_file() and q.name != ".run.lock" and not q.name.endswith(".log"):
            h.update(str(q.relative_to(HERE / folder)).encode()); h.update(q.read_bytes())
    return h.hexdigest()

def same_predictions(fa, fb, names):
    return all(np.array_equal(np.load(HERE / fa / "runs" / f"{n}.npz")["P_te"], np.load(HERE / fb / "runs" / f"{n}.npz")["P_te"])
               and np.array_equal(np.load(HERE / fa / "runs" / f"{n}.npz")["P_va"], np.load(HERE / fb / "runs" / f"{n}.npz")["P_va"]) for n in names)

for f in HERE.glob("outputs_test_sens*"):
    shutil.rmtree(f, ignore_errors=True)

print("\n0. A tiny main grid to compare against", flush=True)
code, out = grid(["grid-seed0", "--epochs", "1"])
check("tiny main grid finishes", code == 0 and len(finished(MAIN)) == 4, f"exit {code}")
if code != 0: print(out[-3000:]); sys.exit(1)
main_hash = tree_hash(MAIN)

print("\n1. Refusals before any run", flush=True)
inc = "outputs_test_sens_main_incomplete"; shutil.copytree(HERE / MAIN, HERE / inc)
next((HERE / inc / "runs").glob("*.json")).unlink()
code, out = sens("outputs_test_sens_a", ["run", "--epochs", "2"], main=inc)
code2, out2 = sens("outputs_test_sens_a", ["status"], main=inc)
check("status says not ready while the main grid is not finished", code2 == 0 and "ready to run: no" in out2, f"exit {code2}")
code2, out2 = sens("outputs_test_sens_a0", ["status"])
check("status says ready once the main grid is finished", code2 == 0 and "ready to run: yes" in out2, f"exit {code2}")
check("refuses while the main grid is not finished", code == 5 and "not finished" in out and not finished("outputs_test_sens_a"), f"exit {code}")
chg = "outputs_test_sens_main_othercode"; shutil.copytree(HERE / MAIN, HERE / chg)
cfg = json.loads((HERE / chg / "results_config.json").read_text()); cfg["settings"]["code"] = "v20-0000000000000000"
(HERE / chg / "results_config.json").write_text(json.dumps(cfg))
code, out = sens("outputs_test_sens_b", ["run", "--epochs", "2"], main=chg)
check("refuses when docbias.py differs from the grid's", code == 5 and "docbias.py differs" in out and not finished("outputs_test_sens_b"), f"exit {code}")
envchg = "outputs_test_sens_main_otherenv"; shutil.copytree(HERE / MAIN, HERE / envchg)
cfg = json.loads((HERE / envchg / "results_config.json").read_text()); cfg["environment"]["torch"] = "0.0.0"
(HERE / envchg / "results_config.json").write_text(json.dumps(cfg))
code, out = sens("outputs_test_sens_c", ["run", "--epochs", "2"], main=envchg)
check("refuses when the environment differs from the grid's", code == 5 and "environment differs" in out and not finished("outputs_test_sens_c"), f"exit {code}")
code, out = subprocess.run([PY, "run_sensitivity.py", "run"], cwd=HERE, env=env(SENS_OUT="somewhere_else", SENS_MAIN_OUT=MAIN), capture_output=True, text=True).returncode, ""
check("test mode refuses folders not named outputs_test*", code == 2 and not (HERE / "somewhere_else").exists(), f"exit {code}")

print("\n2. With the grid's own epoch count, a sensitivity run reproduces the grid run exactly", flush=True)
code, out = sens("outputs_test_sens_same", ["run", "--epochs", "1"])
names = finished("outputs_test_sens_same")
check("runs finish", code == 0 and len(names) == 2, f"exit {code}, {len(names)} runs")
if code != 0: print(out[-3000:])
check("predictions identical to the matching main-grid runs (same data, mask, training and evaluation)", same_predictions("outputs_test_sens_same", MAIN, names))
rows_same = [json.loads((HERE / "outputs_test_sens_same" / "runs" / f"{n}.json").read_text()) for n in names]
rows_main = [json.loads((HERE / MAIN / "runs" / f"{n}.json").read_text()) for n in names]
check("result rows identical apart from the run time", all({k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"} for a, b in zip(rows_same, rows_main)))

print("\n3. Reference sensitivity run without interruption, then check and compare", flush=True)
REF = "outputs_test_sens_ref"
code, out = sens(REF, ["run", "--epochs", "2"])
check("reference runs finish", code == 0 and len(finished(REF)) == 2, f"exit {code}")
code, out = sens(REF, ["check", "--epochs", "2"])
check("check passes, including the exact repeat", code == 0 and "ALL CHECKS PASSED" in out and "PASS  exact repeat" in out, f"exit {code}")
if code != 0: print(out[-3000:])
code, out = sens(REF, ["compare"])
cmp_ok = code == 0 and (HERE / REF / "sensitivity_comparison.csv").exists()
check("compare writes the table", cmp_ok, f"exit {code}")
if cmp_ok:
    import pandas as pd
    t = pd.read_csv(HERE / REF / "sensitivity_comparison.csv")
    four = json.loads((HERE / MAIN / "runs" / "full_text__random__0.5__pu__seed0.json").read_text())
    six = json.loads((HERE / REF / "runs" / "full_text__random__0.5__pu__seed0.json").read_text())
    r = t[(t.finding == "pleural_effusion") & (t.metric == "ap")].iloc[0]
    check("compare table matches the saved rows", abs(r["pu_1ep"] - four["pleural_effusion_ap"]) < 1e-4 and abs(r["pu_2ep"] - six["pleural_effusion_ap"]) < 1e-4
          and abs(r["pu_minus_masked_2ep"] - (six["pleural_effusion_ap"] - json.loads((HERE / REF / "runs" / "full_text__random__0.5__masked__seed0.json").read_text())["pleural_effusion_ap"])) < 1e-3,
          f"columns {list(t.columns)}")
code, out = sens(REF, ["run", "--epochs", "3"])
check("refuses to mix runs made with another epoch count", code == 5 and "different design" in out, f"exit {code}")
code, out = sens(REF, ["status"])
check("status reports 2 of 2", code == 0 and "2 of 2 done" in out, out.strip().splitlines()[-2] if out.strip() else "")

print("\n4. Control+C in the middle of a run, then resume: identical to the reference", flush=True)
INT = "outputs_test_sens_int"
p = sens_popen(INT, ["run", "--epochs", "2"], DOCBIAS_TEST_SLEEP="0.6")
text = ""
for line in p.stdout:
    text += line
    if line.startswith("finished "):
        time.sleep(3); p.send_signal(signal.SIGINT); break
rest, _ = p.communicate(); text += rest or ""
check("Control+C stops with exit 130 and keeps the finished run", p.returncode == 130 and len(finished(INT)) == 1, f"exit {p.returncode}, {len(finished(INT))} runs")
code, out = sens(INT, ["run", "--epochs", "2"])
check("the same command resumes and finishes", code == 0 and len(finished(INT)) == 2 and "1 sensitivity runs remaining" in out, f"exit {code}")
check("resumed results identical to the uninterrupted reference", same_predictions(INT, REF, finished(REF)))

print("\n5. Time limit", flush=True)
TL = "outputs_test_sens_time"
code, out = sens(TL, ["run", "--epochs", "2", "--hours", "0.001"], DOCBIAS_TEST_SLEEP="0.6")
check("stops cleanly after the run in progress", code == 0 and "TIME LIMIT" in out and len(finished(TL)) == 1, f"exit {code}, {len(finished(TL))} runs")

print("\n6. Never at the same time as another training", flush=True)
LK = "outputs_test_sens_lock"
p = sens_popen(LK, ["run", "--epochs", "10"], DOCBIAS_TEST_SLEEP="0.6")   # long enough to outlast the three commands below
text = ""
for line in p.stdout:
    text += line
    if "sensitivity runs remaining" in line: break
time.sleep(2)
code_g, out_g = grid(["grid-seed0", "--epochs", "1"])
code_s, out_s = sens(LK, ["run", "--epochs", "2"])
code_c, out_c = sens("outputs_test_sens_lock2", ["run", "--epochs", "2"])
p.send_signal(signal.SIGINT); p.communicate()
check("a grid command on the main folder refuses while a sensitivity run is going", code_g == 5 and "already running" in out_g, f"exit {code_g}")
check("a second sensitivity run on the same folder refuses", code_s == 5 and "another process" in out_s, f"exit {code_s}")
check("a sensitivity run into another folder also refuses (the main folder is locked)", code_c == 5 and "another process" in out_c, f"exit {code_c}")
p = subprocess.Popen([PY, "run_grid_cli.py", "check", "--seeds", "0"], cwd=HERE, env=env(OUT_DIR=MAIN, DOCBIAS_TEST_SLEEP="3.0"),
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    if line.startswith("repeating"): break
time.sleep(1)
code_s, out_s = sens("outputs_test_sens_lock3", ["run", "--epochs", "2"])
p.send_signal(signal.SIGINT); p.communicate()
check("a sensitivity run refuses while a grid command is running on the main folder", code_s == 5 and "another process" in out_s and not finished("outputs_test_sens_lock3"), f"exit {code_s}")

print("\n7. The main grid's result files were never changed", flush=True)
check("main grid result files unchanged by every sensitivity command", tree_hash(MAIN) == main_hash)

print("\n===== SUMMARY =====")
print("ALL SENSITIVITY TESTS PASSED" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
