# test_determinism.py
# Purpose: decide how to handle training noise (decision 2 in claude/open_issues.md) from measurements, not guesses.
# It answers three questions:
#   1. Without any special setting, do two identical training runs on the Apple GPU give identical predictions?
#      (Expected answer: no. This run shows how large the difference is with the current code.)
#   2. With PyTorch's deterministic setting switched on, do two identical runs on the Apple GPU give identical
#      predictions, or does the setting raise an error?
#   3. How much slower is training on the CPU, and are two identical CPU runs identical?
#
# Safety: it writes only to the folder outputs_determinism_test (created next to this script).
# It never reads or writes outputs/results.csv or anything else in outputs/.
#
# Run from the code folder:   python3 test_determinism.py
# Expected time: about 15 minutes. A progress line appears every 25 batches.
import os, time, json, zlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")              # use the stored copy of CXR-BERT; no website check
os.environ["OUT_DIR"] = "outputs_determinism_test"        # every file the shared code writes goes here, not to outputs/
import numpy as np, torch
from sklearn.metrics import average_precision_score
import run_grid_cli as g                                  # the same data loading, masks and training code the grid uses

# One configuration, taken from the headline analysis: the masked loss, observation-dependent withholding at 0.5, seed 0,
# full report text, one epoch. Every run below uses exactly this configuration, so any difference between two runs is noise.
SEED, MECH, RATE, METHOD = 0, "observation", 0.5, "masked"
tr, va, te = g.make_split(SEED)
rng = np.random.default_rng(10_000 * SEED + zlib.crc32(f"{MECH}-{RATE}".encode()) % 9973)   # same mask as the grid
M = g.withhold(MECH, RATE, g.Y, g.A, rng, class_rates=g.CLASS_RATES)
ids, att = g.encode(g.df["text"], key="full_text")
SUBSET = np.asarray(tr)[:400]       # 400 training reports (25 batches) for the CPU speed comparison, since the CPU is slow
GPU = "mps" if torch.backends.mps.is_available() else g.DEVICE
g.HEARTBEAT = True                  # progress line every 25 batches
out = {}

def train(label, train_idx, device, deterministic):
    # Trains once and returns the predicted probabilities on the test reports (one column per finding) and the seconds taken.
    g.DEVICE = device
    print(f"\n--- {label}: device {device}, deterministic setting {'ON' if deterministic else 'off'}, "
          f"{len(train_idx)} training reports, 1 epoch ---", flush=True)
    t0 = time.time()
    try:
        torch.use_deterministic_algorithms(deterministic)
        P, _ = g.fit_predict(METHOD, ids, att, g.Y, g.O, M, train_idx, te, seed=SEED, epochs=1, bs=g.BS, lr=g.LR, lam=g.LAM)
    except Exception as e:
        sec = time.time() - t0
        print(f"ERROR in {label} after {sec:.0f} s: {type(e).__name__}: {str(e)[:400]}", flush=True)
        out[label] = dict(error=f"{type(e).__name__}: {str(e)[:400]}", seconds=sec)
        return None, sec
    finally:
        torch.use_deterministic_algorithms(False)
    sec = time.time() - t0
    print(f"{label}: finished in {sec:.0f} s", flush=True)
    out[label] = dict(seconds=sec)
    return P, sec

def compare(name, a, b):
    # Two runs are identical only if every predicted probability is exactly equal.
    if a is None or b is None:
        print(f"RESULT {name}: cannot compare, a run failed (see the ERROR line above)"); out[name] = "a run failed"; return
    same = bool(np.array_equal(a, b))
    max_diff = float(np.abs(a - b).max())
    ap_diff = {f: round(abs(average_precision_score(g.Y[te, k], a[:, k]) - average_precision_score(g.Y[te, k], b[:, k])), 4)
               for k, f in enumerate(g.FINDINGS)}
    print(f"RESULT {name}: identical predictions: {same} | largest difference in a predicted probability: {max_diff:.2e} | "
          f"difference in average precision: {ap_diff}", flush=True)
    out[name] = dict(identical=same, max_prob_diff=max_diff, ap_diff=ap_diff)

# Question 1: Apple GPU, current code, run twice
a1, t_gpu_full = train("GPU run 1, setting off", tr, GPU, False)
a2, _ = train("GPU run 2, setting off", tr, GPU, False)
# Question 2: Apple GPU, deterministic setting on, run twice
b1, _ = train("GPU run 3, setting ON", tr, GPU, True)
b2, _ = train("GPU run 4, setting ON", tr, GPU, True)
# Question 3: speed and repeatability on the CPU, on the 400-report subset, with the GPU timed on the same subset
_, t_gpu_sub = train("GPU subset run", SUBSET, GPU, False)
c1, t_cpu_sub = train("CPU subset run 1", SUBSET, "cpu", False)
c2, _ = train("CPU subset run 2", SUBSET, "cpu", False)
g.DEVICE = GPU

print("\n===== SUMMARY =====")
compare("Q1 GPU, setting off", a1, a2)
compare("Q2 GPU, setting ON", b1, b2)
compare("Q3 CPU", c1, c2)
ratio = t_cpu_sub / t_gpu_sub
out["cpu_to_gpu_time_ratio"] = ratio
print(f"RESULT Q3 speed: the CPU took {ratio:.1f} times as long as the Apple GPU on the same {len(SUBSET)} reports "
      f"({t_cpu_sub:.0f} s against {t_gpu_sub:.0f} s; both include predicting the {len(te)} test reports).")
print(f"        At that ratio, a grid that takes about 30 hours on the GPU would take about {30 * ratio:.0f} hours on the CPU.")
(g.OUT_DIR / "determinism_test.json").write_text(json.dumps(out, indent=1))
print(f"Saved to {g.OUT_DIR / 'determinism_test.json'}. Send everything after ===== SUMMARY =====, and any ERROR lines.")
