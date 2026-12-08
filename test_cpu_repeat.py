# test_cpu_repeat.py
# Second test for decision 2 in claude/open_issues.md. The first test (test_determinism.py) showed that the CPU repeated
# exactly, but only on 400 reports and only inside one Python process. This test checks the two things that matter for a
# real grid on the CPU:
#   1. A full epoch on all 2,748 training reports, to measure the real CPU training time instead of an estimate from 25 batches.
#   2. Two separate Python processes, because the long-run launcher starts a fresh process after every stop. If the CPU only
#      repeats exactly inside one process, a restart could change results.
#
# Safety: it writes only to outputs_determinism_test (the same folder as the first test). It never touches outputs/.
#
# Run from the code folder, one after the other:
#   python3 test_cpu_repeat.py 1
#   python3 test_cpu_repeat.py 2
# Each run takes a few minutes. The second run compares itself with the first and prints the result.
import os, sys, time, json, zlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["OUT_DIR"] = "outputs_determinism_test"
import numpy as np, torch
from sklearn.metrics import average_precision_score
import run_grid_cli as g

run = sys.argv[1] if len(sys.argv) > 1 else ""
if run not in ("1", "2"):
    print("Usage: python3 test_cpu_repeat.py 1   (then)   python3 test_cpu_repeat.py 2"); sys.exit(2)

# Same configuration as the first test: masked loss, observation-dependent withholding at 0.5, seed 0, full text, one epoch.
SEED, MECH, RATE, METHOD = 0, "observation", 0.5, "masked"
tr, va, te = g.make_split(SEED)
rng = np.random.default_rng(10_000 * SEED + zlib.crc32(f"{MECH}-{RATE}".encode()) % 9973)
M = g.withhold(MECH, RATE, g.Y, g.A, rng, class_rates=g.CLASS_RATES)
ids, att = g.encode(g.df["text"], key="full_text")
g.DEVICE = "cpu"
g.HEARTBEAT = True
threads = torch.get_num_threads()     # the number of CPU threads PyTorch uses; it must be the same in both runs
print(f"\n--- CPU run {run}: full epoch on {len(tr)} training reports, {threads} CPU threads ---", flush=True)
t0 = time.time()
P, _ = g.fit_predict(METHOD, ids, att, g.Y, g.O, M, tr, te, seed=SEED, epochs=1, bs=g.BS, lr=g.LR, lam=g.LAM)
sec = time.time() - t0
print(f"CPU run {run}: finished in {sec:.0f} s", flush=True)
np.save(g.OUT_DIR / f"cpu_full_run{run}_pred.npy", P)
(g.OUT_DIR / f"cpu_full_run{run}.json").write_text(json.dumps(dict(seconds=sec, threads=threads)))

if run == "2":
    first = g.OUT_DIR / "cpu_full_run1_pred.npy"
    if not first.exists():
        print("Run 1 was not found. Run  python3 test_cpu_repeat.py 1  first, then run 2 again."); sys.exit(1)
    P1 = np.load(first); info1 = json.loads((g.OUT_DIR / "cpu_full_run1.json").read_text())
    same = bool(np.array_equal(P1, P)); max_diff = float(np.abs(P1 - P).max())
    ap_diff = {f: round(abs(average_precision_score(g.Y[te, k], P1[:, k]) - average_precision_score(g.Y[te, k], P[:, k])), 4)
               for k, f in enumerate(g.FINDINGS)}
    print("\n===== SUMMARY =====")
    print(f"RESULT CPU, two separate processes: identical predictions: {same} | largest difference in a predicted probability: "
          f"{max_diff:.2e} | difference in average precision: {ap_diff} | threads: run 1 {info1['threads']}, run 2 {threads}")
    gpu_file = g.OUT_DIR / "determinism_test.json"
    gpu_sec = json.loads(gpu_file.read_text()).get("GPU run 1, setting off", {}).get("seconds") if gpu_file.exists() else None
    cpu_sec = (info1["seconds"] + sec) / 2
    if gpu_sec:
        ratio = cpu_sec / gpu_sec
        print(f"RESULT speed: a full epoch took {cpu_sec:.0f} s on the CPU (average of both runs) against {gpu_sec:.0f} s on the "
              f"Apple GPU in the first test, {ratio:.1f} times as long.")
        print(f"        At that ratio, a grid that takes about 30 hours on the GPU would take about {30 * ratio:.0f} hours on the CPU.")
    else:
        print(f"RESULT speed: a full epoch took {cpu_sec:.0f} s on the CPU. The first test's GPU time was not found, so no ratio.")
    print("Send everything after ===== SUMMARY =====.")
