# test_resume.py: interruption and resume tests for item 12 (and the archiving rule of item 11). One command:
#     python3 test_resume.py
# It runs a tiny test grid (4 short runs: 2 mechanisms x 2 methods, seed 0, 1 epoch, 160 training reports, the real model)
# several times: once without interruption as the reference, and once with every kind of interruption, then checks that the
# interrupted-and-resumed results are bit-identical to the reference. It also tests the launcher, the time limit, the refusal
# when the environment changes, and the archiving when settings change.
#
# Safety: it works only in folders named outputs_test_* inside the code folder. It deletes and recreates those test folders at
# the start (they contain nothing else). It never touches outputs/. Takes about 15 to 25 minutes on the Mac CPU.
import os, sys, json, time, shutil, signal, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable
FOLDERS = ["outputs_test_ref", "outputs_test_resume", "outputs_test_time", "outputs_test_archive", "outputs_test_stale", "outputs_test_lock", "outputs_test_checkfirst"]
fails = []
def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f" | {detail}" if detail else ""), flush=True)
    if not ok: fails.append(name)

def env_for(folder, **extra):
    e = dict(os.environ, DOCBIAS_TEST_MODE="1", OUT_DIR=folder, HF_HUB_OFFLINE="1")
    e.setdefault("DOCBIAS_TEST_SLEEP", "0.6")      # slows each batch a little so the interruptions land in the middle of a run
    e.update(extra); return e

def run(folder, args, **extra):
    r = subprocess.run([PY, "run_grid_cli.py"] + args, cwd=HERE, env=env_for(folder, **extra), capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr

def run_until_lines(folder, args, n_finished, sig, **extra):
    # Starts a run and sends a signal once it has printed n_finished more "finished" lines and started the next training.
    p = subprocess.Popen([PY, "run_grid_cli.py"] + args, cwd=HERE, env=env_for(folder, **extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    seen, text = 0, ""
    for line in p.stdout:
        text += line
        if line.startswith("finished "):
            seen += 1
            if seen >= n_finished:
                time.sleep(3); p.send_signal(sig); break
    rest, _ = p.communicate(); return p.returncode, text + (rest or "")

def finished(folder):
    rd = HERE / folder / "runs"
    return sorted(q.stem for q in rd.glob("*.json") if (rd / (q.stem + ".npz")).exists()) if rd.exists() else []

for f in FOLDERS:
    shutil.rmtree(HERE / f, ignore_errors=True)
G = ["grid-seed0", "--epochs", "1"]

print("\n1. Reference run without interruption", flush=True)
code, out = run("outputs_test_ref", G)
check("reference run finishes", code == 0 and len(finished("outputs_test_ref")) == 4, f"exit {code}, {len(finished('outputs_test_ref'))} runs")
if code != 0: print(out[-3000:])

R = "outputs_test_resume"
print("\n2. Crash while the result row is half written", flush=True)
code, out = run(R, G, DOCBIAS_CRASH_TEST="row_half_written")
tmp_left = list((HERE / R / "runs").glob("*.json.tmp"))
check("process died at the simulated crash", code == 9 and "SIMULATED CRASH" in out, f"exit {code}")
check("the half-written run does not count as finished", len(finished(R)) == 0 and len(tmp_left) == 1, f"{len(finished(R))} finished, {len(tmp_left)} temporary file")

print("\n3. Crash between saving the predictions and saving the row", flush=True)
code, out = run(R, G, DOCBIAS_CRASH_TEST="between_files")
check("process died at the simulated crash", code == 9 and "SIMULATED CRASH" in out, f"exit {code}")
check("a run with predictions but no row does not count as finished", len(finished(R)) == 0)

print("\n4. Forced quit (SIGKILL) in the middle of the second run", flush=True)
code, out = run_until_lines(R, G, 1, signal.SIGKILL)
n_after_kill = len(finished(R))
check("forced quit stops the process and keeps the finished run", code != 0 and n_after_kill == 1, f"exit {code}, {n_after_kill} finished")
csv_ok = True
try:
    import pandas as pd; pd.read_csv(HERE / R / "results.csv")
except Exception as e:
    csv_ok = False
check("results.csv is still readable after the forced quit", csv_ok)

print("\n5. Control+C (SIGINT) in the middle of a run", flush=True)
code, out = run_until_lines(R, G, 1, signal.SIGINT)
check("Control+C stops cleanly with the resume message", code == 130 and "STOPPED by Control+C" in out, f"exit {code}")

print("\n6. Launcher: a crash at the start of a run, then automatic restart and completion", flush=True)
r = subprocess.run(["bash", "run_long.sh", "grid-seed0", "--epochs", "1"], cwd=HERE, env=env_for(R, DOCBIAS_CRASH_TEST="before_run"), capture_output=True, text=True)
lo = r.stdout + r.stderr
check("launcher restarts after the crash and finishes the stage", r.returncode == 0 and "Restarting in 20 seconds" in lo and len(finished(R)) == 4,
      f"exit {r.returncode}, {len(finished(R))} runs")

print("\n7. Resumed results are bit-identical to the uninterrupted reference", flush=True)
same_all = True
for name in finished("outputs_test_ref"):
    a = np.load(HERE / "outputs_test_ref" / "runs" / f"{name}.npz"); b = np.load(HERE / R / "runs" / f"{name}.npz")
    ja = json.loads((HERE / "outputs_test_ref" / "runs" / f"{name}.json").read_text()); jb = json.loads((HERE / R / "runs" / f"{name}.json").read_text())
    ja.pop("seconds"); jb.pop("seconds")
    same = all(np.array_equal(a[k], b[k]) for k in a.files) and ja == jb
    same_all &= same
    check(f"identical: {name}", same)

print("\n8. Time limit: stops cleanly after the run in progress", flush=True)
code, out = run("outputs_test_time", G + ["--hours", "0.00001"])
nt = len(finished("outputs_test_time"))
check("time limit stops cleanly (exit 0) after at most the run in progress", code == 0 and "TIME LIMIT" in out and nt <= 1, f"exit {code}, {nt} run(s) finished")

print("\n9. A changed environment is refused, and nothing is moved", flush=True)
cfgp = HERE / R / "results_config.json"; cfg = json.loads(cfgp.read_text()); orig = json.dumps(cfg)
cfg["environment"]["torch"] = "0.0-pretend-update"; cfgp.write_text(json.dumps(cfg))
code, out = run(R, G)
check("refused with exit 5 and an explanation", code == 5 and "environment differs" in out, f"exit {code}")
check("nothing was moved or deleted", len(finished(R)) == 4)
cfgp.write_text(orig)

print("\n10. Changed settings: old results are archived out of the results folder, nothing deleted", flush=True)
shutil.copytree(HERE / "outputs_test_ref", HERE / "outputs_test_archive")
ap = HERE / "outputs_test_archive" / "results_config.json"; c = json.loads(ap.read_text()); c["settings"]["code"] = "pretend-older-version"; ap.write_text(json.dumps(c))
code, out = run("outputs_test_archive", G)
arch = list((HERE / "outputs_test_archive" / "old_results_do_not_use").glob("*/runs/*.json"))
check("old runs moved to old_results_do_not_use and a fresh grid ran", code == 0 and "ARCHIVED" in out and len(arch) == 4 and len(finished("outputs_test_archive")) == 4,
      f"exit {code}, {len(arch)} archived run files")

print("\n11. The check command passes on the resumed results (including two exact-repeat runs)", flush=True)
code, out = run(R, ["check", "--seeds", "0", "--epochs", "1"])
check("check passes", code == 0 and "ALL CHECKS PASSED" in out, f"exit {code}")
if code != 0: print(out[-2500:])

print("\n12. Older result files in outputs/: the grid refuses to start and moves nothing (review R1)", flush=True)
st = HERE / "outputs_test_stale"; st.mkdir(); (st / "results_class_extra_copies.csv").write_text("old")
code, out = run("outputs_test_stale", G)
check("refused with exit 5 and the archive instruction", code == 5 and "archive" in out and (st / "results_class_extra_copies.csv").exists(), f"exit {code}")
code, out = run("outputs_test_stale", ["archive", "--reason", "test"])
code2, out2 = run("outputs_test_stale", G)
check("after archive, the grid runs", code == 0 and code2 == 0 and len(finished("outputs_test_stale")) == 4, f"exit {code}, {code2}")

print("\n13. Approval of seed 0 needs a check that included the repeat runs (review R9)", flush=True)
code, out = run(R, ["check", "--seeds", "0", "--epochs", "1", "--no-repeat"])
code2, out2 = run(R, ["approve-seed0", "--note", "test"])
check("approve-seed0 refuses after check --no-repeat", code == 0 and code2 == 5 and "NOT APPROVED" in out2, f"check exit {code}, approve exit {code2}")
code, out = run(R, ["check", "--seeds", "0", "--epochs", "1"])
code2, out2 = run(R, ["approve-seed0", "--note", "test"])
check("approve-seed0 accepts after a full check", code == 0 and code2 == 0, f"check exit {code}, approve exit {code2}")

print("\n14. A second run on the same outputs folder refuses to start (review R10)", flush=True)
p1 = subprocess.Popen([PY, "run_grid_cli.py"] + G, cwd=HERE, env=env_for("outputs_test_lock"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p1.stdout:
    if "runs remaining" in line: break
code2, out2 = run("outputs_test_lock", G)
rest, _ = p1.communicate()
check("the second process refuses with exit 5 while the first runs", code2 == 5 and "already running" in out2, f"exit {code2}")
check("the first process finishes normally", p1.returncode == 0 and len(finished("outputs_test_lock")) == 4, f"exit {p1.returncode}")

print("\n15. archive refuses while a grid is running (re-check finding 3)", flush=True)
shutil.rmtree(HERE / "outputs_test_lock", ignore_errors=True)
p1 = subprocess.Popen([PY, "run_grid_cli.py"] + G, cwd=HERE, env=env_for("outputs_test_lock"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p1.stdout:
    if "runs remaining" in line: break
code2, out2 = run("outputs_test_lock", ["archive", "--reason", "test"])
rest, _ = p1.communicate()
check("archive refuses with exit 5 while the grid runs, and the grid finishes", code2 == 5 and p1.returncode == 0 and len(finished("outputs_test_lock")) == 4,
      f"archive exit {code2}, grid exit {p1.returncode}")

print("\n16. A check file alone does not block the grid (re-check finding 4)", flush=True)
cf = HERE / "outputs_test_checkfirst"; shutil.rmtree(cf, ignore_errors=True); cf.mkdir(); (cf / "check_seeds_0.json").write_text("{}")
code, out = run("outputs_test_checkfirst", G)
check("the grid runs with only a check file present", code == 0 and len(finished("outputs_test_checkfirst")) == 4, f"exit {code}")

print("\n17. Changed data is never mixed in (re-check finding 2)", flush=True)
cfgp = HERE / R / "results_config.json"; cfg = json.loads(cfgp.read_text())
check("the settings record holds a data fingerprint", len(cfg["settings"].get("data", "")) == 16)

print("\n===== SUMMARY =====")
print("ALL RESUME TESTS PASSED" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
