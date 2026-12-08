# test_gradients.py
# Purpose: decision 4 in claude/open_issues.md. Is the joint method's worse calibration caused by gradient clipping
# (a problem in the training setup) or by how the observation task shares the encoder (a property of the method)?
#
# It trains the masked baseline and the joint method, each with and without gradient clipping, under two withholding
# mechanisms, and measures on TRAINING data only:
#   - how often the combined gradient is larger than the clipping limit of 1.0 (with clipping on, those steps are scaled down)
#   - on the shared encoder: the size of the label-loss gradient and of the observation-loss gradient, and whether they point
#     the same way (cosine similarity: +1 same direction, 0 unrelated, -1 opposite)
#   - the training label loss in each epoch
# It never computes validation or test scores. The training code is the grid's own (run_grid_cli.py): this script only
# watches it, except that clipping is switched off in the "no clipping" runs.
#
# Conclusions, fixed before the test (2026-10-24):
#   1. If removing clipping closes at least half of the joint method's gap to the masked baseline in training label loss
#      (epoch 2), clipping is a real cause: the clipping rule then changes for every method, and the change is tested.
#      Otherwise clipping is ruled out and stays at 1.0 as the report describes.
#   2. If clipping is ruled out, the gradient measurements describe how much the observation task dominates the encoder and
#      whether the two tasks conflict. The report states this as a measured property of the method at lambda = 1.
#
# Safety: writes only to outputs_gradient_test. Never touches outputs/.
# Run from the code folder:   python3 test_gradients.py        (about 1 hour; a progress line every 25 batches)
import os, time, json, zlib
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["OUT_DIR"] = "outputs_gradient_test"
import numpy as np, torch
import run_grid_cli as g

torch.set_num_threads(8)              # same thread count as the CPU repeatability tests
g.DEVICE = "cpu"
SEED, EPOCHS, MEASURE_EVERY = 0, 2, 5  # gradients are measured on every 5th batch (extra work, so not on every batch)
CONFIGS = [("observation", 0.5), ("label", 0.7)]
METHODS = ["masked", "joint"]
real_clip = torch.nn.utils.clip_grad_norm_
real_compute_loss = g.compute_loss
RealTwoHead = g.TwoHead

state = {}                             # filled per training run
class WatchedTwoHead(RealTwoHead):     # the same model; it only records itself so the encoder's parameters can be found
    def __init__(self, *a, **k):
        super().__init__(*a, **k); state["model"] = self

def flat(grads):
    return torch.cat([x.reshape(-1) for x in grads if x is not None])

def watched_compute_loss(method, lg_y, lg_o, y, vis, o_true, o_target, est, lam, aux=None):
    loss, parts = real_compute_loss(method, lg_y, lg_o, y, vis, o_true, o_target, est, lam, aux)
    state["label_loss"].append(parts["label"])
    if state["batch"] % MEASURE_EVERY == 0:
        enc = [p for p in state["model"].enc.parameters() if p.requires_grad]
        # The same two loss terms that compute_loss adds up for "masked" and "joint" (lambda = 1)
        label_loss = (g.bce(lg_y, y) * vis).sum() / vis.sum().clamp_min(1)
        gl = flat(torch.autograd.grad(label_loss, enc, retain_graph=True, allow_unused=True))
        rec = dict(batch=state["batch"], label_grad=float(gl.norm()))
        if method == "joint":
            obs_loss = g.bce(lg_o, o_target).mean()
            go = flat(torch.autograd.grad(obs_loss, enc, retain_graph=True, allow_unused=True))
            rec.update(obs_grad=float(go.norm()), cosine=float(torch.dot(gl, go) / (gl.norm() * go.norm()).clamp_min(1e-12)))
        state["grads"].append(rec)
    state["batch"] += 1
    return loss, parts

def watched_clip(params, max_norm, *a, **k):
    # Returns the size of the combined gradient before clipping. With clipping off, nothing is scaled.
    total = real_clip(params, max_norm if state["clip"] else float("inf"), *a, **k)
    state["norms"].append(float(total))
    return total

g.TwoHead, g.compute_loss, torch.nn.utils.clip_grad_norm_ = WatchedTwoHead, watched_compute_loss, watched_clip
g.HEARTBEAT = True
tr, va, te = g.make_split(SEED)
ids, att = g.encode(g.df["text"], key="full_text")
nb = -(-len(tr) // g.BS)               # batches per epoch
results = {}
for mech, rate in CONFIGS:
    rng = np.random.default_rng(10_000 * SEED + zlib.crc32(f"{mech}-{rate}".encode()) % 9973)   # the grid's mask
    M = g.withhold(mech, rate, g.Y, g.A, rng, class_rates=g.CLASS_RATES)
    for method in METHODS:
        for clip in (True, False):
            name = f"{mech} {rate} | {method} | clipping {'on' if clip else 'off'}"
            print(f"\n--- {name} ---", flush=True)
            state.update(clip=clip, batch=0, label_loss=[], grads=[], norms=[])
            t0 = time.time()
            g.fit_predict(method, ids, att, g.Y, g.O, M, tr, te, seed=SEED, epochs=EPOCHS, bs=g.BS, lr=g.LR, lam=g.LAM)   # test predictions are discarded
            ll = np.array(state["label_loss"]); norms = np.array(state["norms"])
            r = dict(seconds=time.time() - t0,
                     label_loss_by_epoch=[float(ll[e * nb:(e + 1) * nb].mean()) for e in range(EPOCHS)],
                     share_of_steps_above_limit=float((norms > 1.0).mean()),   # with clipping off: the steps that would have been clipped
                     median_gradient_size=float(np.median(norms)),
                     median_label_grad_on_encoder=float(np.median([x["label_grad"] for x in state["grads"]])))
            if method == "joint":
                r["median_obs_grad_on_encoder"] = float(np.median([x["obs_grad"] for x in state["grads"]]))
                r["median_obs_to_label_ratio"] = float(np.median([x["obs_grad"] / max(x["label_grad"], 1e-12) for x in state["grads"]]))
                r["median_cosine"] = float(np.median([x["cosine"] for x in state["grads"]]))
                r["share_cosine_negative"] = float(np.mean([x["cosine"] < 0 for x in state["grads"]]))
            results[name] = r
            print(f"{name}: done in {r['seconds']:.0f} s", flush=True)
            (g.OUT_DIR / "gradient_test.json").write_text(json.dumps(dict(results=results, raw_last_run=state["grads"]), indent=1))

print("\n===== SUMMARY =====")
for name, r in results.items():
    line = (f"{name}: training label loss by epoch {[round(x, 4) for x in r['label_loss_by_epoch']]} | steps above the clipping limit of 1.0 "
            f"{100 * r['share_of_steps_above_limit']:.0f}% | median gradient size {r['median_gradient_size']:.2f} | "
            f"median label gradient on encoder {r['median_label_grad_on_encoder']:.3f}")
    if "median_cosine" in r:
        line += (f" | median observation gradient {r['median_obs_grad_on_encoder']:.3f} (ratio to label {r['median_obs_to_label_ratio']:.1f}) | "
                 f"median cosine {r['median_cosine']:.2f}, negative in {100 * r['share_cosine_negative']:.0f}% of measured batches")
    print(line)
print("\nCONCLUSION 1 (rule fixed before the test):")
for mech, rate in CONFIGS:
    k = lambda m, c: results[f"{mech} {rate} | {m} | clipping {c}"]["label_loss_by_epoch"][-1]
    gap = k("joint", "on") - k("masked", "on"); closed = k("joint", "on") - k("joint", "off")
    if gap <= 0:
        verdict = "joint has no higher training label loss than masked here, so this measure shows no gap for clipping to explain"
    else:
        share = closed / gap
        verdict = (f"removing clipping closes {100 * share:.0f}% of the gap ({gap:.4f}): "
                   + ("at least half, so clipping IS a real cause" if share >= 0.5 else "less than half, so clipping is ruled out"))
    print(f"  {mech} {rate}: {verdict}")
print(f"\nSaved to {g.OUT_DIR / 'gradient_test.json'}. Send everything after ===== SUMMARY =====.")
