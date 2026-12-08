# test_v20_mac.py: the checks that need the real data and the real CXR-BERT model on the Mac CPU. One command:
#     python3 test_v20_mac.py
# 1. Sentence masking leaves no NegBio mention phrase in any masked report (item 10), with the new share of empty reports.
# 2. CXR-BERT gives exactly the same output from word vectors as from token ids, which the positive-unlabeled mixup relies on
#    (item 5c).
# 3. Every one of the 9 methods repeats exactly when trained twice (item 12), on a small slice (400 training reports, 1 epoch)
#    so it takes about 15 minutes. It also checks the positive-unlabeled row per finding (review R3) and the selective
#    12.5 percent rule (review R4) on the real data.
# It writes only to outputs_test_mac. It never touches outputs/.
import os, sys, json, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["OUT_DIR"] = "outputs_test_mac"
import numpy as np, torch
import docbias as d
fails = []
def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f" | {detail}" if detail else ""), flush=True)
    if not ok: fails.append(name)

env = d.environment_record()
print("\nenvironment:", json.dumps(env)); print("data fingerprint:", d.data_fingerprint(), "| code version:", d.CODE_VERSION)
import re as _re
check("the stored CXR-BERT version is recorded (a 40-character commit id)", bool(_re.fullmatch(r"[0-9a-f]{40}", env["model_revision"])), env["model_revision"])
print("\n1. Sentence masking (item 10)")
check("no masked report contains a NegBio mention phrase", all(v == 0 for v in d.MASK_LEAKS.values()), str(d.MASK_LEAKS))
print(f"      share of reports left with no text after masking: {float((d.df['text_masked'].str.len() == 0).mean()):.3f} (v18: 0.015)")

print("\n2. CXR-BERT from word vectors (item 5c)")
torch.manual_seed(0)
m = d.TwoHead(3, obs_head=False).eval()
ids, att = d.encode(d.df["text"], key="full_text")
b = np.arange(32); L = d.pad_len(att[b], att.shape[1])
with torch.no_grad():
    a, _ = m(ids[b][:, :L], att[b][:, :L])
    v, _ = m.forward_vectors(m.word_vectors(ids[b][:, :L]), att[b][:, :L])
check("same output from word vectors as from token ids", torch.equal(a, v), f"largest difference {float((a - v).abs().max()):.2e}")
del m

print("\n3. Every method repeats exactly (item 12)")
tr, va, te = d.make_split(0); tr, va, te = tr[:400], va[:100], te[:200]
M = d.mask_for("random", 0.5, 0)          # random withholding hides positives too, so every loss term is exercised
for method in d.METHODS:
    t0 = time.time()
    r1 = d.fit_predict(method, ids, att, d.Y, d.O, M, tr, te, va=va, seed=0, epochs=1, log=lambda *_: None)
    r2 = d.fit_predict(method, ids, att, d.Y, d.O, M, tr, te, va=va, seed=0, epochs=1, log=lambda *_: None)
    same = np.array_equal(r1["P_te"], r2["P_te"]) and np.array_equal(r1["P_va"], r2["P_va"])
    info = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r1["info"].items() if k != "seconds"}
    check(f"{method} repeats exactly ({time.time() - t0:.0f} s for both)", same, json.dumps(info) if info else "")
    if method == "pu":
        # Rows are judged on the full training split of every seed (the 400-report slice above is too small to show prevalence).
        rows = {s: d.pu_settings(d.Y, d.mask_for("random", 0.5, s), d.make_split(s)[0]) for s in d.SEEDS}
        ok = all(r["rows"] == ["COCO", "VOC", "VOC"] for r in rows.values())
        check("PU row per finding by training prevalence, every seed (review R3): pleural effusion COCO, opacity and cardiomegaly VOC", ok,
              "; ".join(f"seed {s}: " + ", ".join(f"{f} {r['prev'][k]:.3f} {r['rows'][k]}" for k, f in enumerate(d.FINDINGS)) for s, r in rows.items()))
    if method == "selective":
        priors_ok = all(info[f"sel_prior_{f}"] <= d.CSL_ETA for f in d.FINDINGS)
        check("selective ignores 12.5 percent of withheld labels (review R4)", priors_ok and abs(info["sel_ignored_share"] - 0.125) < 0.01,
              f"ignored share {info['sel_ignored_share']:.4f}")

print("\n===== SUMMARY =====")
print("ALL MAC TESTS PASSED" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
