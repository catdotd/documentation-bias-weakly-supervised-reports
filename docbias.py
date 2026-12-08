# docbias.py
# The one shared code file for the documentation-bias project (CSC 8851). The notebook and the Terminal scripts both load
# this file, so their code cannot drift apart. Long runs are started only from Terminal (run_grid_cli.py), never from the
# notebook. Every decision this code implements is recorded, with its source, in the project document claude/open_issues.md;
# the item numbers in the comments below ("item 5") refer to that list.
#
# Settings read from the environment before anything else (run_grid_cli.py sets them from its command-line options):
#   DOCBIAS_DEVICE   cpu (default) or cuda. The Apple GPU is never chosen (item 2: it does not repeat exactly).
#   DOCBIAS_THREADS  number of CPU threads PyTorch uses (default 8, the value in the repeatability tests). Recorded with results.
#   OPENI_DIR, NEGBIO_CSV, OUT_DIR, MODEL_NAME   data locations, output folder and encoder, as before.
import os, re, json, warnings, zlib, time, sys, shutil, platform
from pathlib import Path

DEVICE = os.environ.get("DOCBIAS_DEVICE", "cpu")
if DEVICE not in ("cpu", "cuda"):
    raise SystemExit(f"DOCBIAS_DEVICE must be cpu or cuda, not {DEVICE!r}. The Apple GPU (mps) is not allowed: it does not repeat exactly.")
THREADS = int(os.environ.get("DOCBIAS_THREADS", "8"))
if DEVICE == "cuda":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # required by PyTorch for exact repeats on NVIDIA GPUs; must be set before torch starts

import numpy as np, pandas as pd
import xml.etree.ElementTree as ET
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss, precision_recall_curve
warnings.filterwarnings("ignore")
pd.set_option("display.width", 150); pd.set_option("display.max_colwidth", 140)

CODE_DIR = Path(__file__).resolve().parent                       # the project's code folder (where this file lives)
OPENI_DIR = Path(os.environ.get("OPENI_DIR", "ecgen-radiology"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "outputs")); OUT_DIR.mkdir(exist_ok=True)
import hashlib
CODE_FINGERPRINT = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]   # changes with ANY edit to this file (review R8)
CODE_VERSION = "v20-" + CODE_FINGERPRINT   # recorded with every result; a different value means different code (item 11)

SEEDS = [0, 1, 2, 3, 4]
STATES = ["pos", "neg", "unc", "none"]
MAX_RATE = 0.70          # highest withholding rate used in experiments

# ============================================================================================================================
# 1. Data: reports, MeSH reference labels, NegBio assertion states (unchanged from v18)
# ============================================================================================================================
# Assertion states come from NegBio (CheXpert-labeler pipeline), converted by negbio_to_csv_all.py into
# a long table with columns report_id, observation, state (pos, neg, unc, none).
NEGBIO_CSV = Path(os.environ.get("NEGBIO_CSV", str(Path.home() / "negbio_states_all.csv")))
if not NEGBIO_CSV.exists():
    raise FileNotFoundError(f"{NEGBIO_CSV} not found. Run negbio_to_csv_all.py in the NegBio environment first.")

# Target findings. 'nb' is the NegBio observation name. 'mesh' is matched against lower-cased MeSH strings
# (major + automatic tags). 'mask' is terminology removed in the masked-sentence setting (together with MENTION_PHRASES below).
TARGETS = {
    "pleural_effusion": dict(nb="Pleural Effusion", mesh=r"effusion", mesh_exclude=r"pericardial",
                             mask=r"effusion|pleural|costophrenic|blunt|fluid|meniscus", primary=True),
    "opacity":          dict(nb="Airspace Opacity", mesh=r"opacity|infiltrat|airspace disease|consolidat", mesh_exclude=None,
                             mask=r"opacit|infiltrat|airspace|consolidat", primary=False),
    "cardiomegaly":     dict(nb="Cardiomegaly", mesh=r"cardiomegaly", mesh_exclude=None,
                             mask=r"cardiomegal|cardiac|heart|cardiomediastinal", primary=False),
}
FINDINGS = list(TARGETS)
PRIMARY = [f for f, s in TARGETS.items() if s["primary"]][0]
PRIMARY_K = FINDINGS.index(PRIMARY)

# The exact phrases NegBio uses to see each finding (see negbio_rules_reference.md). This is the project's single rule for
# "mentioned": the manual review, the sentence masking (item 10) and the analysis all use this one list.
MENTION_PHRASES = {
    "pleural_effusion": ["pleural fluid", "effusion"],
    "opacity": ["opaci", "airspace disease", "air-space disease", "air space disease", "infiltrat", "consolidat"],
    "cardiomegaly": ["cardiomegaly", "the heart", "heart size", "cardiac enlargement", "cardiac size", "cardiac shadow",
                     "cardiac contour", "cardiac silhouette", "enlarged heart"],
}
def normalize_for_phrases(text):
    return text.lower().replace("air space", "airspace")     # the same rewrite NegBio's input received
def has_phrase(text, f):
    t = normalize_for_phrases(text)
    return any(p in t for p in MENTION_PHRASES[f])

def parse_report(path):
    root = ET.parse(path).getroot()
    sec = {a.get("Label"): (a.text or "").strip() for a in root.iter("AbstractText")}
    return dict(
        report_id=path.stem,
        indication=sec.get("INDICATION", ""),
        findings=sec.get("FINDINGS", ""),
        impression=sec.get("IMPRESSION", ""),
        mesh_major=[(m.text or "").strip() for m in root.iter("major")],
        mesh_auto=[(m.text or "").strip() for m in root.iter("automatic")],
        images=[p.get("id") for p in root.iter("parentImage")],
    )

def mesh_label(codes, spec):
    for c in codes:
        cl = c.lower()
        if re.search(spec["mesh"], cl) and not (spec["mesh_exclude"] and re.search(spec["mesh_exclude"], cl)):
            return 1
    return 0

print("OPENI_DIR:", OPENI_DIR.resolve(), "| files:", len(list(OPENI_DIR.glob("*.xml"))))
_files = sorted(OPENI_DIR.glob("*.xml"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
df = pd.DataFrame([parse_report(p) for p in _files])
df["text"] = (df["findings"] + " " + df["impression"]).str.strip()
_n_all = len(df)
df = df[df["text"].str.len() > 0].reset_index(drop=True)
print(f"reports parsed: {_n_all} | with Findings or Impression text: {len(df)}")

df["mesh_all"] = df["mesh_major"] + df["mesh_auto"]
for _f, _spec in TARGETS.items():
    df[f"y_{_f}"] = df["mesh_all"].apply(lambda c: mesh_label(c, _spec))

nb_long = pd.read_csv(NEGBIO_CSV, dtype=str)
assert set(df["report_id"]) <= set(nb_long["report_id"]), "NegBio output does not cover all reports"
nb_states = nb_long.pivot(index="report_id", columns="observation", values="state")
for _f, _spec in TARGETS.items():
    df[f"a_{_f}"] = df["report_id"].map(nb_states[_spec["nb"]]).fillna("none")
for _f in FINDINGS:
    df[f"o_{_f}"] = (df[f"a_{_f}"] != "none").astype(int)
print("assertion source:", NEGBIO_CSV, "| label prevalence:", {f: round(float(df[f"y_{f}"].mean()), 3) for f in FINDINGS})

# Arrays used by every experiment
Y = df[[f"y_{f}" for f in FINDINGS]].values.astype(int)
A = df[[f"a_{f}" for f in FINDINGS]].values
O = df[[f"o_{f}" for f in FINDINGS]].values.astype(int)

# Test mode (DOCBIAS_TEST_MODE=1): a tiny grid on small splits, for the resume and interruption tests only. It refuses to
# write anywhere except a folder whose name starts with "outputs_test", so test results can never mix with real ones.
TEST_MODE = os.environ.get("DOCBIAS_TEST_MODE") == "1"
TEST_SLEEP = float(os.environ.get("DOCBIAS_TEST_SLEEP", "0")) if TEST_MODE else 0.0
if TEST_MODE and not OUT_DIR.name.startswith("outputs_test"):
    raise SystemExit("DOCBIAS_TEST_MODE=1 requires OUT_DIR to be a folder whose name starts with outputs_test")

def make_split(seed, y=None):
    y = df[f"y_{PRIMARY}"].values if y is None else y
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.20, random_state=seed, stratify=y)
    tr, va = train_test_split(tr, test_size=0.125, random_state=seed, stratify=y[tr])   # 0.125 of 0.8 = 0.10
    tr, va, te = np.sort(tr), np.sort(va), np.sort(te)
    if TEST_MODE:
        return tr[:160], va[:80], te[:120]
    return tr, va, te

CLASS_RATES = {PRIMARY: 0.7, "opacity": 0.5, "cardiomegaly": 0.3}   # used by the "class" mechanism

def withhold(mech, rate, Y, A, rng, class_rates=None, hide_states=("none", "neg")):
    # Y, A: (n, K) arrays of labels and assertion states. Returns boolean (n, K), True = label withheld.
    assert rate <= MAX_RATE + 1e-9, f"rate {rate} above cap {MAX_RATE}"
    n, K = Y.shape
    if mech == "random":
        p = np.full((n, K), rate)
    elif mech == "class":
        p = np.tile(np.array([class_rates[f] for f in FINDINGS])[None, :], (n, 1))
    elif mech == "assertion":
        p = np.where(np.isin(A, hide_states), rate, 0.0)
    elif mech == "observation":
        p = np.where(A == "none", rate, 0.0)
    elif mech == "label":
        p = np.where(Y == 1, rate, 0.0)
    else:
        raise ValueError(mech)
    return rng.random((n, K)) < p

def mask_for(mech, rate, seed):
    # The withholding mask of one (mechanism, rate, seed). The same mask is used for every method and both text settings.
    rng = np.random.default_rng(10_000 * seed + zlib.crc32(f"{mech}-{rate}".encode()) % 9973)   # stable across restarts
    return withhold(mech, rate if rate is not None else 0.0, Y, A, rng, class_rates=CLASS_RATES)

# Sentence masking (item 10): a sentence is removed when it matches the mask terms of any finding OR contains any NegBio
# mention phrase of any finding (after the same "air space" rewrite). Report Section 3.3: "every sentence that matches the
# terminology of any target finding is also removed ... so the wording does not reveal the hidden label."
ALL_MASK_RE = re.compile("|".join(s["mask"] for s in TARGETS.values()), re.I)
_ALL_PHRASES = [p for f in FINDINGS for p in MENTION_PHRASES[f]]
def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
def sentence_reveals_finding(s):
    return bool(ALL_MASK_RE.search(s)) or any(p in normalize_for_phrases(s) for p in _ALL_PHRASES)
def mask_sentences(text):
    return " ".join(s for s in split_sentences(text) if not sentence_reveals_finding(s))

df["text_masked"] = df["text"].apply(mask_sentences)
MASK_LEAKS = {f: int(df["text_masked"].apply(lambda t: has_phrase(t, f)).sum()) for f in FINDINGS}
print("share of reports left with no text after masking:", round(float((df["text_masked"].str.len() == 0).mean()), 3),
      "| masked reports still containing a NegBio mention phrase (must be 0):", MASK_LEAKS)
assert all(v == 0 for v in MASK_LEAKS.values()), f"sentence masking leaves mention phrases: {MASK_LEAKS}"

# ============================================================================================================================
# 2. Metrics (item 9)
# ============================================================================================================================
def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if sel.any():
            out += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return out

def best_f1_threshold(y, p):
    # Threshold that maximizes F1 on the validation split (item 9, point 2). Candidate thresholds are the predicted values
    # themselves; ties go to the first (lowest) threshold. Lipton, Elkan and Narayanaswamy (arXiv 1402.1892): a fixed 0.5 is
    # generally not the F1-optimal threshold, especially at low prevalence.
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec[:-1] + rec[:-1] > 0, 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None), 0.0)
    return float(thr[int(np.argmax(f1))])

def evaluate(y, p, thr=0.5, val_thr=None):
    out = dict(auroc=roc_auc_score(y, p), ap=average_precision_score(y, p),
               f1=f1_score(y, p >= thr), brier=brier_score_loss(y, p), ece=float(ece(y, p)))
    if val_thr is not None:
        out["f1_valthr"] = f1_score(y, p >= val_thr); out["valthr"] = val_thr
    return out

def by_state(y, p, a, thr=0.5):
    # What the model does inside each documentation state (a state with one class has no AUROC, so report rates)
    rows = []
    for s in STATES:
        sel = a == s
        if sel.any():
            rows.append(dict(state=s, n=int(sel.sum()), label_rate=y[sel].mean(), mean_pred=p[sel].mean(), pred_pos_rate=(p[sel] >= thr).mean()))
    return pd.DataFrame(rows)

# ============================================================================================================================
# 3. Model and device
# ============================================================================================================================
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, BertConfig, BertModel
torch.set_num_threads(THREADS)
if DEVICE == "cuda":
    if not torch.cuda.is_available():
        raise SystemExit("DOCBIAS_DEVICE=cuda, but no NVIDIA GPU is available here.")
    torch.use_deterministic_algorithms(True)          # PyTorch's exact-repeat mode; works on NVIDIA GPUs (not on the Apple GPU)
    torch.backends.cudnn.benchmark = False

MODEL_NAME = os.environ.get("MODEL_NAME", "microsoft/BiomedVLP-CXR-BERT-specialized")   # "tiny-random" = tests only
print("device:", DEVICE, "| CPU threads:", torch.get_num_threads(), "| encoder:", MODEL_NAME)

_MODEL_REVISION = None
def model_revision():
    # The exact version (Hugging Face commit) of the stored CXR-BERT weights, so a changed download is detected (review, minor).
    global _MODEL_REVISION
    if _MODEL_REVISION is None:
        if MODEL_NAME == "tiny-random":
            _MODEL_REVISION = "tiny-random"
        else:
            # The stored copy lives in .../snapshots/<commit hash>/; that folder name is the exact version of the files used.
            from huggingface_hub import snapshot_download
            try:
                _MODEL_REVISION = Path(snapshot_download(MODEL_NAME, local_files_only=True)).name
            except Exception as e:
                raise NotReady(f"cannot find the stored copy of {MODEL_NAME} to record its version ({type(e).__name__}: {e})")
    return _MODEL_REVISION

def environment_record():
    # Everything that must stay the same for results to repeat exactly (item 12). A grid refuses to continue if any of it changes.
    import sklearn, transformers, tokenizers, huggingface_hub, safetensors
    return dict(device=DEVICE, threads=torch.get_num_threads(), python=platform.python_version(), torch=torch.__version__,
                transformers=transformers.__version__, tokenizers=tokenizers.__version__, huggingface_hub=huggingface_hub.__version__,
                safetensors=safetensors.__version__, numpy=np.__version__, sklearn=sklearn.__version__, pandas=pd.__version__,
                machine=platform.machine(), system=platform.system(), model_revision=model_revision())

def data_fingerprint():
    # The data the numbers depend on: report ids, full and masked text, MeSH labels and NegBio states (re-check finding 2).
    # A re-run of NegBio, a different XML folder or a changed masking rule gives a different value, and the grid refuses to mix.
    h = hashlib.sha256()
    for col in ["report_id", "text", "text_masked"]:
        h.update("\x1f".join(df[col].astype(str)).encode()); h.update(b"\x1e")
    h.update(Y.tobytes()); h.update("\x1f".join(map(str, A.ravel())).encode())
    return h.hexdigest()[:16]

class HashTokenizer:
    # Only for MODEL_NAME="tiny-random" tests where the real vocabulary is not available. Uses a fixed hash (not Python's
    # hash(), which changes between processes), so tests repeat across processes too.
    def __call__(self, texts, max_length=64, **kw):
        ids = torch.zeros(len(texts), max_length, dtype=torch.long); att = torch.zeros(len(texts), max_length, dtype=torch.long)
        for i, t in enumerate(texts):
            toks = [101] + [1000 + (zlib.crc32(w.encode()) % 20000) for w in t.lower().split()][: max_length - 2] + [102]
            ids[i, : len(toks)] = torch.tensor(toks); att[i, : len(toks)] = 1
        return dict(input_ids=ids, attention_mask=att)

def load_encoder(name):
    if name == "tiny-random":
        return BertModel(BertConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128, vocab_size=30522))
    return AutoModel.from_pretrained(name, trust_remote_code=True)

def load_tokenizer(name):
    return HashTokenizer() if name == "tiny-random" else AutoTokenizer.from_pretrained(name, trust_remote_code=True)

class TwoHead(nn.Module):
    def __init__(self, K, name=MODEL_NAME, obs_head=True):
        super().__init__()
        self.enc = load_encoder(name)
        d = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.label_head = nn.Linear(d, K)                       # p_ik: finding labeled present
        self.obs_head = nn.Linear(d, K) if obs_head else None   # q_ik: finding mentioned in the report
    def _heads(self, h):
        h = self.drop(h)
        return self.label_head(h), (self.obs_head(h) if self.obs_head is not None else None)
    def forward(self, ids, att):
        return self._heads(self.enc(input_ids=ids, attention_mask=att).last_hidden_state[:, 0])
    def word_vectors(self, ids):
        # The encoder's first step: each token turned into a vector (CXR-BERT's word-embedding table). Used only by the
        # positive-unlabeled baseline's mixup (item 5c).
        return self.enc.get_input_embeddings()(ids)
    def forward_vectors(self, vectors, att):
        # The same model as forward(), but starting from word vectors instead of token ids. Position and segment information
        # is still added inside the encoder, exactly as for token ids. CXR-BERT's forward() requires input_ids as an argument
        # and accepts inputs_embeds (modeling_cxrbert.py), so input_ids is passed as None.
        return self._heads(self.enc(input_ids=None, attention_mask=att, inputs_embeds=vectors).last_hidden_state[:, 0])

# ============================================================================================================================
# 4. Losses
# ============================================================================================================================
class VisibilityRate:
    # Running estimate, per finding, of P(label visible | observed) and P(label visible | not observed)
    def __init__(self, K, device, decay=0.99):
        self.num = torch.zeros(2, K, device=device); self.den = torch.full((2, K), 1e-6, device=device); self.decay = decay
    def update(self, q, vis):
        with torch.no_grad():
            d = self.decay
            self.num[0] = d * self.num[0] + (q * vis).sum(0);       self.den[0] = d * self.den[0] + q.sum(0)
            self.num[1] = d * self.num[1] + ((1 - q) * vis).sum(0); self.den[1] = d * self.den[1] + (1 - q).sum(0)
    def prob(self, q):
        v1 = self.num[0] / self.den[0].clamp_min(1e-6); v0 = self.num[1] / self.den[1].clamp_min(1e-6)
        return (q * v1 + (1 - q) * v0).clamp_min(0.05)

def ipw_weights(vprob, vis):
    # Self-normalized inverse-probability weights (SNIPS, Schnabel et al. [10], Section 3.3, Eq. 11): rescaled to mean 1 over the
    # visible pairs of each finding in the batch. Small known bias in exchange for lower variance (item 8; about 11 percent of the
    # bias remains at batch size 16 in the review's simulation).
    w = (1.0 / vprob) * vis
    mean_visible = w.sum(0) / vis.sum(0).clamp_min(1)
    return w / mean_visible.clamp_min(1e-8)

def bce(logit, target):
    return F.binary_cross_entropy_with_logits(logit, target, reduction="none")

# ---- Positive-unlabeled baseline (item 5): paper [6], Yuan, Zhang and Huang, following the authors' code
#      (github.com/TAKELAMAG/PU-MLC, src/loss_functions/vpu_loss.py) wherever paper and code differ.
# gamma and alpha: paper [6] v1, Appendix A, for 10% to 90% known labels, one row per dataset. Mixup weight: authors' code.
PU_ROWS = {
    "VOC":  dict(prevalence=1.5 / 20, alpha=2.0, gamma={0.1: 0.85, 0.2: 0.65, 0.3: 0.55, 0.4: 0.50, 0.5: 0.45, 0.6: 0.35, 0.7: 0.15, 0.8: 0.05, 0.9: 0.01}),
    "COCO": dict(prevalence=2.9 / 80, alpha=1.0, gamma={0.1: 0.55, 0.2: 0.50, 0.3: 0.35, 0.4: 0.30, 0.5: 0.25, 0.6: 0.20, 0.7: 0.15, 0.8: 0.10, 0.9: 0.05}),
}
# Assumption (item 5b, review R3): paper [6] sets gamma to balance the unlabeled term against the positive term ("the imbalance
# is severer on smaller ratios ..."), and publishes values only for its two datasets. No source says how to carry them to new
# data. We assume class prevalence is the property that matters, and, for each finding, use the published row of the dataset
# whose average class prevalence is closest (absolute difference) to that finding's prevalence in the training labels.
# Average prevalence per class: PASCAL VOC 1.5 positive labels per image over 20 classes, MS-COCO 2.9 over 80 (Cole et al. 2021,
# Appendix C, Table A3). With this study's data: pleural effusion (about 4.8%) -> COCO, opacity (14.8%) and cardiomegaly (9.7%) -> VOC.
PU_MIX_ALPHA = 0.3          # Beta(0.3, 0.3) mixing weight (authors' train.py: args.mix_alpha = 0.3)
PU_LAMBDA = 1.0             # weight of the mixup term (paper [6] Eq. 8: "we set lambda = 1 in all experiments")
PU_TAU_FLOOR = 1e-6         # numerical safety only: the authors' code divides by the temperature with no floor

def pu_row_for_prevalence(prev):
    return min(PU_ROWS, key=lambda r: abs(PU_ROWS[r]["prevalence"] - prev))

def pu_gamma_for_share(share, row="VOC"):
    # Rule (item 5b): known-label share rounded to the nearest 10 percent (halves up); shares above 90 percent use the 90 percent
    # value, shares below 10 percent use the 10 percent value.
    r = min(0.9, max(0.1, np.floor(share * 10 + 0.5) / 10))
    return PU_ROWS[row]["gamma"][round(r, 1)]

def pu_settings(Y, M, tr):
    # Per finding, from TRAINING labels only: prevalence -> row; share of positive labels that stay visible -> gamma; row -> alpha.
    pos = Y[tr] == 1
    prev = [float(pos[:, k].mean()) for k in range(Y.shape[1])]
    share = [float((pos[:, k] & ~M[tr][:, k]).sum() / max(pos[:, k].sum(), 1)) for k in range(Y.shape[1])]
    rows = [pu_row_for_prevalence(p) for p in prev]
    gam = [pu_gamma_for_share(sh, rw) for sh, rw in zip(share, rows)]
    alpha = [PU_ROWS[rw]["alpha"] for rw in rows]
    return dict(prev=prev, share=share, rows=rows, gamma=gam, alpha=alpha)

def pu_var_loss(lg_y, y, vis, gamma, alpha):
    # Authors' vpuLoss.forward, line by line (equal up to float rounding, about 1e-6). gamma and alpha: one value per finding.
    std = alpha * ((lg_y - lg_y.mean(0)).pow(2).sum(0) / lg_y.shape[0]).pow(0.5)
    tau = torch.where(std > 1.0, torch.ones_like(std), std).clamp_min(PU_TAU_FLOOR).detach()   # tau = min(alpha * Std(s_c), 1), Eq. 10
    positive = ((y * vis) > 0.5).float()                     # known positives: visible labels equal to 1
    unlabeled = torch.ones_like(positive)                    # every sample is unlabeled, positives included (Section III-A; code: ones_like)
    num_p_rec = positive.sum(0).pow(-1); num_p_rec = torch.where(torch.isinf(num_p_rec), torch.zeros_like(num_p_rec), num_p_rec)
    num_x_rec = unlabeled.sum(0).pow(-1)
    out_log = torch.log(torch.sigmoid(lg_y / tau) + 1e-10)
    out_p_log, out_x_log = out_log * positive, out_log * unlabeled
    out_sig = torch.sigmoid(lg_y / tau)
    with torch.no_grad():
        pt1 = ((1 - out_sig) * unlabeled).sum(0) * num_x_rec
        w_u = torch.pow(1 - pt1, gamma)                       # re-balance factor: temperature-scaled, as in the authors' code (item 5a)
    p_loss = (torch.log(torch.exp(out_p_log) + 1e-10) * num_p_rec).sum()
    u_loss = (torch.log(torch.exp(out_x_log).sum(0) * num_x_rec + 1e-10) * w_u).sum()
    return u_loss - p_loss                                    # summed over findings (code: .sum()); a finding with no positive keeps its unlabeled term

def pu_mixup_loss(model, ids_b, att_b, lg_y, y, vis):
    # Authors' mixup.forward, adapted to text (item 5c): the two halves of the batch are blended at the word vectors, the
    # encoder's first step, instead of at the image pixels. Everything else follows the code. Blending word vectors is the
    # established text form of mixup, "wordMixup" (Guo, Mao and Zhang 2019, arXiv 1905.08941), which is studied with trainable
    # word embeddings (and fixed ones). Here the word vectors are not detached, so the mixup term also trains the embedding table,
    # as follows from mixing trainable embeddings (the paper does not state the gradient path in words) (review R2).
    B = ids_b.shape[0]; h1, h2 = B // 2, -(-B // 2)
    if h1 == 0:
        return lg_y.sum() * 0.0                               # a batch of one report cannot be split into two halves
    out_log = torch.log(torch.sigmoid(lg_y) + 1e-10)          # the model's own predictions on the unmixed batch (not detached, as in the code)
    positive = ((y * vis) > 0.5).float(); unlabeled = 1.0 - positive
    target = positive + out_log.exp() * unlabeled             # soft targets: 1 for known positives, the model's probability otherwise
    v = model.word_vectors(ids_b)
    v1, t1, a1 = v[:h1], target[:h1], att_b[:h1]
    v2, t2, a2 = v[h2:], target[h2:], att_b[h2:]
    if v2.shape[0] == 0:
        v2, t2, a2 = v1, t1, a1
    perm = torch.randperm(v1.shape[0])
    lam = torch.distributions.beta.Beta(PU_MIX_ALPHA, PU_MIX_ALPHA).sample()
    v_mix = v1[perm] * lam + v2 * (1 - lam)
    t_mix = t1[perm] * lam + t2 * (1 - lam)
    att_mix = torch.maximum(a1[perm], a2)                     # a position is real text if it is real text in either report
    lg_mix, _ = model.forward_vectors(v_mix, att_mix)
    out_mix_log = torch.log(torch.sigmoid(lg_mix) + 1e-10)
    return ((torch.log(t_mix + 1e-10) - out_mix_log).pow(2).sum(0) * (1.0 / v1.shape[0])).sum()

# ---- Selective-loss baseline (item 6): paper [7], Ben-Baruch et al., with the authors' settings for simulated MS-COCO with
#      random hiding of each label (github.com/Alibaba-MIIL/PartialLabelingCSL, README "RPS" example), and their loss code
#      (src/loss_functions/partial_asymmetric_loss.py, mode "selective").
CSL_G_POS, CSL_G_NEG, CSL_G_UNANN = 0.0, 1.0, 4.0      # focusing values (README: --gamma_pos=0 --gamma_neg=1 --gamma_unann=4)
CSL_ETA = 0.5                                           # prior threshold (README: --prior_threshold=0.5)
# Likelihood rule (item 6, review R4). Paper [7] Section 4.1: K lets the method "walk on a continuous scale between the Negative
# and Ignore modes" (K = 0 Negative, K = C Ignore). In the authors' simulated-COCO setting (README RPS example: each label hidden
# with probability 0.5, 80 classes, --likelihood_topk=5) about 40 labels per image are withheld and 5 of them are ignored, which
# is 12.5 percent. This study keeps that point on the scale in every mechanism: in each batch, the 12.5 percent of the WITHHELD
# labels that the model finds most likely present are ignored (the authors' code also applies K across the whole batch). The
# fraction that does not make a whole label is carried to the next batch, so over training exactly 12.5 percent are ignored.
CSL_IGNORE_SHARE = 5 / 40

def selective_loss(lg_y, y, vis, prior, stats=None, n_top=None):
    xs_pos = torch.sigmoid(lg_y); xs_neg = 1.0 - xs_pos
    t_pos = (vis * y); t_neg = (vis * (1 - y)); t_un = 1.0 - vis
    with torch.no_grad():
        w = torch.ones_like(lg_y)
        ignore_cls = prior > CSL_ETA                                        # class rule (Eq. 7)
        w[:, ignore_cls] = 0.0
        w = ((w + (t_un == 0).float()) > 0).float()                         # annotated labels always count (code: targets_weights += targets != -1)
        un_idx = torch.where(t_un.flatten() > 0)[0]
        if n_top is None:                                                   # likelihood rule (item 6, review R4)
            quota = CSL_IGNORE_SHARE * len(un_idx) + (stats["carry"] if stats is not None else 0.0)
            n_top = int(np.floor(quota))
            if stats is not None: stats["carry"] = quota - n_top
        if n_top > 0 and len(un_idx) > 0:
            order = torch.argsort(xs_neg.flatten()[un_idx])                 # lowest negative probability = most likely present
            wf = w.flatten(); wf[un_idx[order[:n_top]]] = 0.0; w = wf.view_as(w)
        if stats is not None:
            n_un = float(t_un.sum()); stats["withheld"] += n_un
            stats["ignored"] += float(((w == 0) & (t_un > 0)).sum())
    bce_pos = t_pos * torch.log(torch.clamp(xs_pos, min=1e-8))
    bce_neg = t_neg * torch.log(torch.clamp(xs_neg, min=1e-8))
    bce_un = t_un * torch.log(torch.clamp(xs_neg, min=1e-8))
    loss = bce_pos + bce_neg + bce_un
    with torch.no_grad():
        asym = torch.pow(1 - xs_pos * t_pos - xs_neg * (t_neg + t_un), CSL_G_POS * t_pos + CSL_G_NEG * t_neg + CSL_G_UNANN * t_un)
    return -(loss * asym * w).sum()                                         # summed, as in the authors' code

def compute_loss(method, lg_y, lg_o, y, vis, o_true, o_target, est, lam, aux=None):
    # y, vis, o_true, o_target: float tensors (B, K). o_target is o_true except for the two shuffled controls.
    L = bce(lg_y, y)
    n_vis = vis.sum().clamp_min(1)
    parts = {}
    if method == "bce_neg":
        return bce(lg_y, y * vis).mean(), parts
    if method in ("masked", "joint", "joint_shuffled"):
        # The masked loss: Durand et al.'s standard BCE over known labels (Eq. 1 with g = 1), averaged over the visible labels in
        # the batch; also paper [7]'s Ignore mode (item 7). The joint method's label loss is the same loss.
        label_loss = (L * vis).sum() / n_vis
    elif method == "negbio_weighted":
        est.update(o_true, vis); w = ipw_weights(est.prob(o_true), vis)
        label_loss = (L * w).sum() / n_vis
    elif method in ("joint_weighted", "joint_weighted_shuffled"):
        q = torch.sigmoid(lg_o).detach()
        est.update(q, vis); w = ipw_weights(est.prob(q), vis)
        label_loss = (L * w).sum() / n_vis
    elif method == "pu":
        label_loss = pu_var_loss(lg_y, y, vis, aux["pu_gamma"], aux["pu_alpha"])
    elif method == "selective":
        label_loss = selective_loss(lg_y, y, vis, aux["prior"], aux.get("sel_stats"))
    else:
        raise ValueError(method)
    parts["label"] = float(label_loss)
    if method.startswith("joint"):
        obs_loss = bce(lg_o, o_target).mean(); parts["obs"] = float(obs_loss)
        return label_loss + lam * obs_loss, parts
    return label_loss, parts

METHODS = ["bce_neg", "masked", "pu", "selective", "negbio_weighted", "joint", "joint_weighted", "joint_shuffled", "joint_weighted_shuffled"]

# ============================================================================================================================
# 5. Memory guard (kept from v18; on the CPU it watches the process memory)
# ============================================================================================================================
import gc
try:
    import psutil
except ImportError:
    psutil = None
MEM_LIMIT_GB = float(os.environ.get("MEM_LIMIT_GB", "10.0"))

class MemoryLimitExceeded(RuntimeError):
    pass

def free_memory():
    gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()

def memory_gb():
    return psutil.Process().memory_info().rss / 1e9 if psutil else float("nan")

def gpu_gb():
    try: return torch.cuda.memory_reserved() / 1e9 if DEVICE == "cuda" else float("nan")
    except Exception: return float("nan")

def free_system_gb():
    return psutil.virtual_memory().available / 1e9 if psutil else float("nan")

def memory_line():
    g = gpu_gb()
    return (f"GPU {g:.1f} GB, " if g == g else "") + f"in RAM {memory_gb():.1f} GB, system free {free_system_gb():.1f} GB"

def check_memory():
    u = max(memory_gb(), gpu_gb()) if gpu_gb() == gpu_gb() else memory_gb()
    if u == u and u > MEM_LIMIT_GB:
        free_memory()
        u2 = max(memory_gb(), gpu_gb()) if gpu_gb() == gpu_gb() else memory_gb()
        if u2 > MEM_LIMIT_GB:
            raise MemoryLimitExceeded(f"memory is still {u2:.1f} GB after clearing (limit {MEM_LIMIT_GB} GB). Every finished run is saved; the Terminal launcher restarts itself.")

# ============================================================================================================================
# 6. Training
# ============================================================================================================================
def pad_len(att_batch, max_len, step=32):
    # Padding trimmed to the longest report in the batch and rounded up to a multiple of 32. The model reads the first token
    # only and padding is masked in attention, so the padding length does not change its outputs.
    need = int(att_batch.sum(1).max())
    return min(max_len, -(-need // step) * step)

HEARTBEAT = False      # when True, training prints a progress line every 25 batches
_ENC_CACHE = {}
def encode(texts, name=MODEL_NAME, max_len=256, key=None):
    if key is not None and key in _ENC_CACHE: return _ENC_CACHE[key]
    tok = load_tokenizer(name)
    out = tok(list(texts), padding="max_length", truncation=True, max_length=max_len, return_tensors="pt") if name != "tiny-random" \
        else tok(list(texts), max_length=min(max_len, 64))
    res = (out["input_ids"], out["attention_mask"])
    if key is not None: _ENC_CACHE[key] = res
    return res

def text_of(setting):
    return {"full_text": df["text"], "masked_sentences": df["text_masked"]}[setting]

def _predict(model, ids, att, idx, bs=64):
    P, Q = [], []
    idx = np.asarray(idx)
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]; L_max = pad_len(att[b], att.shape[1])
            lg_y, lg_o = model(ids[b][:, :L_max].to(DEVICE), att[b][:, :L_max].to(DEVICE))
            P.append(torch.sigmoid(lg_y).cpu().numpy()); Q.append(torch.sigmoid(lg_o).cpu().numpy() if lg_o is not None else None)
    return np.concatenate(P), (np.concatenate(Q) if Q[0] is not None else None)

def fit_predict(*args, **kwargs):
    # The model, the optimizer and their tensors are always released when a run ends, also after an error.
    try:
        return _fit_predict(*args, **kwargs)
    finally:
        free_memory()

def _fit_predict(method, ids, att, Y, O, M, tr, te, va=None, seed=0, epochs=2, bs=16, lr=2e-5, lam=1.0, name=MODEL_NAME,
                 log=print, val_each_epoch=False, _prior_only=False):
    # Trains on the training reports (labels withheld where M is True) and returns a dict:
    #   P_te, Q_te: test probabilities (label head, observation head or None); P_va: validation probabilities (when va is given);
    #   info: what the method did (positive-unlabeled gamma per finding, selective prior and ignored share);
    #   val_curve: per-epoch validation average precision and calibration error per finding (pilot only).
    torch.manual_seed(seed); np.random.seed(seed); t_fit = time.time()
    K = Y.shape[1]
    model = TwoHead(K, name, obs_head=method.startswith("joint")).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    Yt = torch.tensor(Y, dtype=torch.float32); Ot = torch.tensor(O, dtype=torch.float32)
    Vt = torch.tensor(~M, dtype=torch.float32)
    O_target = Ot.clone()
    tr = np.asarray(tr)
    if method in ("joint_shuffled", "joint_weighted_shuffled"):
        perm = np.random.default_rng(seed + 12345).permutation(len(tr)); O_target[tr] = Ot[tr][perm]
    est = VisibilityRate(K, DEVICE)
    aux, info = {}, {}
    if method == "pu":
        st = pu_settings(Y, M, tr)
        aux["pu_gamma"] = torch.tensor(st["gamma"], dtype=torch.float32, device=DEVICE)
        aux["pu_alpha"] = torch.tensor(st["alpha"], dtype=torch.float32, device=DEVICE)
        for k, f in enumerate(FINDINGS):
            info.update({f"pu_prevalence_{f}": st["prev"][k], f"pu_row_{f}": st["rows"][k], f"pu_alpha_{f}": st["alpha"][k],
                         f"pu_known_share_{f}": st["share"][k], f"pu_gamma_{f}": st["gamma"][k]})
    if method == "selective":
        # Label prior from a temporary model trained in Ignore mode (the masked loss) and applied to the training reports
        # (paper [7] Section 4.2, Eq. 10), same seed and epochs.
        prior = fit_predict("masked", ids, att, Y, O, M, tr, tr, seed=seed, epochs=epochs, bs=bs, lr=lr, lam=lam, name=name,
                            log=lambda *_: None, _prior_only=True)["prior"]
        aux["prior"] = torch.tensor(prior, dtype=torch.float32, device=DEVICE)
        aux["sel_stats"] = dict(withheld=0.0, ignored=0.0, carry=0.0)
        info.update({f"sel_prior_{f}": float(prior[k]) for k, f in enumerate(FINDINGS)})
    val_curve = []
    for ep in range(epochs):
        model.train(); order = np.random.default_rng(seed + ep).permutation(tr); tot = 0.0
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            L_max = pad_len(att[b], att.shape[1])
            ids_b, att_b = ids[b][:, :L_max].to(DEVICE), att[b][:, :L_max].to(DEVICE)
            lg_y, lg_o = model(ids_b, att_b)
            y_b, v_b = Yt[b].to(DEVICE), Vt[b].to(DEVICE)
            loss, parts = compute_loss(method, lg_y, lg_o, y_b, v_b, Ot[b].to(DEVICE), O_target[b].to(DEVICE), est, lam, aux)
            if method == "pu":
                loss = loss + PU_LAMBDA * pu_mixup_loss(model, ids_b, att_b, lg_y, y_b, v_b)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += float(loss) * len(b)
            if TEST_SLEEP: time.sleep(TEST_SLEEP)       # tests only: slows the tiny test model down so an interruption lands mid-run
            if (s // bs) % 25 == 0:
                check_memory()
                if HEARTBEAT:
                    print(f"    [{method}] epoch {ep + 1}/{epochs} batch {s // bs + 1}/{-(-len(order) // bs)} | {time.time() - t_fit:.0f}s elapsed | {memory_line()}", flush=True)
        log(f"  [{method}] epoch {ep + 1}/{epochs} loss {tot / len(order):.4f}")
        if val_each_epoch:
            model.eval(); pv, _ = _predict(model, ids, att, va)
            val_curve.append({f: dict(ap=float(average_precision_score(Y[va, k], pv[:, k])), ece=float(ece(Y[va, k], pv[:, k])))
                              for k, f in enumerate(FINDINGS)})
            log("    validation AP after epoch %d: %s" % (ep + 1, {f: round(val_curve[-1][f]["ap"], 4) for f in FINDINGS}))
    model.eval()
    if _prior_only:
        p_tr, _ = _predict(model, ids, att, tr)
        return dict(prior=p_tr.mean(0))
    if method == "selective":
        st = aux["sel_stats"]; info["sel_ignored_share"] = st["ignored"] / max(st["withheld"], 1.0)
    P_te, Q_te = _predict(model, ids, att, te)
    P_va = _predict(model, ids, att, va)[0] if va is not None else None
    info["seconds"] = time.time() - t_fit
    return dict(P_te=P_te, Q_te=Q_te, P_va=P_va, info=info, val_curve=val_curve)

# ============================================================================================================================
# 7. Saving results safely (item 12) and archiving outdated results (item 11)
# ============================================================================================================================
RESULTS_CSV = OUT_DIR / "results.csv"
RUNS_DIR = OUT_DIR / "runs"                     # one file per finished run; results.csv is rebuilt from these
PILOT_DIR = OUT_DIR / "pilot"
PILOT_JSON = OUT_DIR / "pilot_epochs.json"
CONFIG_JSON = OUT_DIR / "results_config.json"
SEED0_APPROVAL = OUT_DIR / "seed0_approved.json"
ARCHIVE_ROOT = (OUT_DIR / "old_results_do_not_use") if TEST_MODE else (CODE_DIR / "old_results_do_not_use")   # tests archive inside their own folder
RUN_KEY = ["setting", "mech", "rate", "method", "seed"]
BS, LR, LAM = 16, 2e-5, 1.0      # fixed for every run
PILOT_TOLERANCE, PILOT_MAX_EPOCHS, EPOCH_CAP = 0.01, 6, 4   # item 3

GRID = dict(
    settings=["full_text", "masked_sentences"],
    mechanisms=[("observation", 0.5), ("observation", 0.7), ("random", 0.5), ("class", None), ("assertion", 0.5), ("label", 0.5), ("assertion", 0.7), ("label", 0.7)],
    methods=METHODS,
    seeds=SEEDS,
)
if TEST_MODE:
    GRID = dict(settings=["full_text"], mechanisms=[("random", 0.5), ("class", None)], methods=["masked", "pu"], seeds=[0])
RESULT_COLUMNS = (RUN_KEY + ["frac_hidden_train", "seconds"]
                  + [f"{f}_{m}" for f in FINDINGS for m in ["auroc", "ap", "f1", "f1_valthr", "valthr", "brier", "ece"]]
                  + ["obs_head_auroc"] + [f"{PRIMARY}_{st}_meanpred" for st in STATES]
                  + [f"pu_{x}_{f}" for x in ["prevalence", "row", "alpha", "known_share", "gamma"] for f in FINDINGS]
                  + [f"sel_prior_{f}" for f in FINDINGS] + ["sel_ignored_share"])

CRASH_TEST_POINT = os.environ.get("DOCBIAS_CRASH_TEST", "") if TEST_MODE else ""   # tests only: simulate a crash while saving
def _crash_here(point):
    # Simulated crash for the interruption tests: happens once per point and test folder (a marker file records it).
    marker = OUT_DIR / f"crash_test_{point}.marker"
    if CRASH_TEST_POINT == point and not marker.exists():
        marker.write_text(point); print(f"SIMULATED CRASH at {point}", flush=True); os._exit(9)

def _full_sync(fd):
    # On macOS, fsync does not empty the drive's own cache; F_FULLFSYNC does (review, minor).
    try:
        import fcntl
        if hasattr(fcntl, "F_FULLFSYNC"):
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC); return
    except OSError:
        pass
    os.fsync(fd)

def atomic_write_bytes(path, data, crash_point=None):
    # Writes to a temporary file, forces it to disk, then renames it over the target in one step. A stop at any moment leaves
    # either the old file or the new file, never a half-written one.
    path = Path(path); tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data); fh.flush(); _full_sync(fh.fileno())
    if crash_point: _crash_here(crash_point)
    os.replace(tmp, path)
    try:                                                   # also record the rename itself on disk
        dfd = os.open(str(path.parent), os.O_RDONLY); os.fsync(dfd); os.close(dfd)
    except OSError:
        pass

def atomic_write_text(path, text, crash_point=None):
    atomic_write_bytes(path, text.encode(), crash_point)

def run_name(setting, mech, rate, method, seed):
    return f"{setting}__{mech}__{rate}__{method}__seed{seed}"

def config_now(epochs):
    return dict(settings=dict(model=MODEL_NAME, epochs=int(epochs), bs=BS, lr=LR, lam=LAM, weight_decay=0.01, findings=FINDINGS,
                              code=CODE_VERSION, data=data_fingerprint(), grid=json.loads(json.dumps(GRID))),
                environment=environment_record())

GRID_RESULT_PATTERNS = ["results*.csv", "results_config.json", "remaining_*.txt", "seed0_approved.json", "check_seeds_*.json", "runs"]
NOT_STALE = ["check_seeds_*.json"]          # a check run before the grid exists is harmless and must not block the grid (re-check finding 4)
PILOT_PATTERNS = ["pilot_epochs.json", "pilot_all_findings.json", "timing_check.json", "pilot"]

def stale_outputs():
    # Result files in outputs/ that do not belong to a v20 grid or pilot (for example everything from v18). The pilot and the grid
    # refuse to start while any exist, so old results can never be mixed in or archived together with new ones (review R1).
    def found(patterns):
        return [p.name for pat in patterns if pat not in NOT_STALE for p in OUT_DIR.glob(pat)
                if not (p.is_dir() and not any(p.iterdir()))]   # empty folders do not count
    stale = []
    if not CONFIG_JSON.exists():
        stale += found(GRID_RESULT_PATTERNS)
    if not (PILOT_DIR / "pilot_config.json").exists():
        stale += found(PILOT_PATTERNS)
    return sorted(set(stale))

def refuse_if_stale():
    st = stale_outputs()
    if st:
        raise NotReady("outputs/ still holds older results (" + ", ".join(st[:6]) + ("..." if len(st) > 6 else "")
                       + '). Move them out first with:  python3 run_grid_cli.py archive --reason "starting v20"')

def archive_outputs(reason, include_logs=False, include_pilot=True):
    # Moves every result file out of outputs/ into old_results_do_not_use/<date and time>/ (item 11). Nothing is deleted.
    # Audit tables and the manual review files are kept, because they are not experiment results. Run logs are moved only by
    # the explicit "archive" command (never the log the current command is writing).
    stamp = time.strftime("%Y%m%d_%H%M%S"); dest = ARCHIVE_ROOT / stamp; moved = []
    patterns = GRID_RESULT_PATTERNS + (PILOT_PATTERNS if include_pilot else []) + (["long_run_*.log"] if include_logs else [])
    for pat in patterns:
        for p in sorted(OUT_DIR.glob(pat)):
            if p.name == "long_run_archive.log": continue
            dest.mkdir(parents=True, exist_ok=True); shutil.move(str(p), str(dest / p.name)); moved.append(p.name)
    if moved:
        (dest / "WHY.txt").write_text(f"{reason}\nMoved on {time.strftime('%Y-%m-%d %H:%M:%S')}. These results must not be used.\n")
        print(f"ARCHIVED {len(moved)} item(s) to {dest} ({reason}): {', '.join(moved)}")
    else:
        print("Nothing to archive in", OUT_DIR)
    return dest if moved else None

class NotReady(Exception):
    # A run that must not start (for example: no pilot result yet, or the tiny test model in a real run).
    pass

class EnvironmentChanged(NotReady):
    pass

def prepare_results(epochs):
    # A grid continues only with the same settings AND the same environment (item 12).
    #   Different settings or code version: the old results belong to another experiment, so they are archived (item 11).
    #   Different environment (device, threads, package versions): the grid refuses to continue, because results would no
    #   longer repeat exactly. Nothing is moved; restore the environment, or archive deliberately with the "archive" command.
    if MODEL_NAME == "tiny-random" and os.environ.get("ALLOW_TINY_FOR_TESTS") != "1":
        raise NotReady("MODEL_NAME is tiny-random, which is for tests only.")
    refuse_if_stale()
    cfg = config_now(epochs)
    check_pilot_matches(cfg)
    if CONFIG_JSON.exists():
        old = json.loads(CONFIG_JSON.read_text())
        if old.get("settings") != cfg["settings"]:
            archive_outputs("grid settings or code changed", include_pilot=False)   # the current pilot was just checked and is kept
        elif old.get("environment") != cfg["environment"]:
            diff = {k: (old.get("environment", {}).get(k), v) for k, v in cfg["environment"].items() if old.get("environment", {}).get(k) != v}
            raise EnvironmentChanged("the environment differs from the one this grid started with (old, now): " + json.dumps(diff)
                                     + ". Restore it (for example the same package versions and device) and run again.")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_JSON.exists():
        atomic_write_text(CONFIG_JSON, json.dumps(cfg, indent=1))

def _without_epochs(settings):
    return {k: v for k, v in settings.items() if k != "epochs"}

def check_pilot_matches(cfg):
    # The grid uses the pilot's epoch count only if the pilot was made with the same code, settings and environment (review R1).
    if TEST_MODE: return                                  # the resume tests run the grid without a pilot
    pc = PILOT_DIR / "pilot_config.json"
    if not pc.exists() or not PILOT_JSON.exists():
        raise NotReady("Run the pilot first: it fixes the epoch count for every method.")
    old = json.loads(pc.read_text())
    if _without_epochs(old["settings"]) != _without_epochs(cfg["settings"]):
        raise NotReady("the pilot was made with different code, data or settings. Archive (python3 run_grid_cli.py archive --reason ...) and rerun the pilot.")
    if old["environment"] != cfg["environment"]:
        raise EnvironmentChanged("the environment differs from the pilot's. Restore it (same device, threads, package versions, model) and run again.")

def finished_runs():
    # A run counts as finished only when both its result row and its predictions were saved completely.
    out = {}
    for p in RUNS_DIR.glob("*.json"):
        try:
            row = json.loads(p.read_text())
        except Exception:
            continue
        if (RUNS_DIR / (p.stem + ".npz")).exists():
            out[p.stem] = row
    return out

def rebuild_results_csv():
    rows = list(finished_runs().values())
    table = pd.DataFrame(rows, columns=RESULT_COLUMNS).sort_values(["seed", "mech", "rate", "setting", "method"]) if rows else pd.DataFrame(columns=RESULT_COLUMNS)
    atomic_write_text(RESULTS_CSV, table.to_csv(index=False))

def load_results(verbose=False):
    # Kept here because the checks use it. The rate of the "class" mechanism is stored as the text "None" and must stay text.
    r = pd.read_csv(RESULTS_CSV, dtype={"rate": str}, keep_default_na=False, na_values=[""])
    r["rate"] = r["rate"].astype(str)
    if verbose:
        print(f"results.csv: {len(r)} runs")
    return r
# Analysis code (tables, figures) goes in analysis.py, NOT here: any edit to this file changes the code fingerprint and, after
# the pilot, forces a pilot rerun (re-check finding 8). Freeze this file before the pilot.

# ============================================================================================================================
# 8. Pilot (item 3) and grid (items 1, 12, 13)
# ============================================================================================================================
PILOT = dict(mech="observation", rate=0.5, methods=["masked", "joint"], settings=["full_text", "masked_sentences"], seeds=[0, 1, 2])

def run_pilot(until=None):
    # 12 trainings of 6 epochs each; validation average precision and calibration error after every epoch. Each finished
    # training is saved, so the pilot resumes where it stopped. The test split is never used.
    if MODEL_NAME == "tiny-random" and os.environ.get("ALLOW_TINY_FOR_TESTS") != "1":
        raise NotReady("MODEL_NAME is tiny-random, which is for tests only.")
    refuse_if_stale()
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_path = PILOT_DIR / "pilot_config.json"; cfg = config_now(PILOT_MAX_EPOCHS)
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != cfg:
            raise EnvironmentChanged("the pilot's settings or environment differ from when it started. Archive it with the 'archive' command, or restore the environment.")
    else:
        atomic_write_text(cfg_path, json.dumps(cfg, indent=1))
    for seed in PILOT["seeds"]:
        tr, va, te = make_split(seed); M = mask_for(PILOT["mech"], PILOT["rate"], seed)
        for setting in PILOT["settings"]:
            ids, att = encode(text_of(setting), key=setting)
            for method in PILOT["methods"]:
                path = PILOT_DIR / f"{setting}__{method}__seed{seed}.json"
                if path.exists(): continue
                if until and time.time() >= until:
                    print("TIME LIMIT reached; the pilot stops here and resumes next time.", flush=True); return None
                print(f"\npilot: {setting}, {method}, seed {seed}", flush=True)
                out = fit_predict(method, ids, att, Y, O, M, tr, te, va=va, seed=seed, epochs=PILOT_MAX_EPOCHS, bs=BS, lr=LR, lam=LAM, val_each_epoch=True)
                atomic_write_text(path, json.dumps(dict(setting=setting, method=method, seed=seed, curve=out["val_curve"], seconds=out["info"]["seconds"])))
    return decide_epochs()

def decide_epochs():
    # Rule fixed before the pilot (item 3): for each finding, setting and method (twelve curves), average over the three seeds;
    # take the smallest epoch count within 0.01 of that curve's best; the chosen count is the largest of the twelve, capped at 4.
    runs = [json.loads(p.read_text()) for p in sorted(PILOT_DIR.glob("*__seed*.json"))]
    curves, per_curve = {}, {}
    for f in FINDINGS:
        for setting in PILOT["settings"]:
            for method in PILOT["methods"]:
                rs = [r for r in runs if r["setting"] == setting and r["method"] == method]
                assert len(rs) == len(PILOT["seeds"]), f"pilot incomplete for {setting} {method}"
                mean = np.mean([[ep[f]["ap"] for ep in r["curve"]] for r in rs], axis=0)
                name = f"{f} | {setting} | {method}"
                curves[name] = [float(x) for x in mean]
                per_curve[name] = int(next(e + 1 for e, a in enumerate(mean) if a >= mean.max() - PILOT_TOLERANCE))
    needed = max(per_curve.values()); chosen = min(needed, EPOCH_CAP)
    result = dict(chosen=chosen, needed_by_rule=needed, cap=EPOCH_CAP, capped=needed > EPOCH_CAP, tolerance=PILOT_TOLERANCE,
                  epochs_per_curve=per_curve, mean_validation_ap=curves, design=PILOT)
    atomic_write_text(PILOT_JSON, json.dumps(result, indent=1))
    print("\nPILOT RESULT: epochs needed per curve:", json.dumps(per_curve, indent=1))
    print(f"Epoch count for every method: {chosen}" + (f" (the rule asked for {needed}; capped at {EPOCH_CAP}, to be reported as a training-budget limit)" if needed > EPOCH_CAP else ""))
    return chosen

def chosen_epochs():
    if not PILOT_JSON.exists():
        raise NotReady("Run the pilot first: it fixes the epoch count for every method.")
    return json.loads(PILOT_JSON.read_text())["chosen"]

def all_runs(grid=GRID, seeds=None):
    seeds = grid["seeds"] if seeds is None else seeds
    return [(se, m, r, me, sd) for sd in seeds for m, r in grid["mechanisms"] for se in grid["settings"] for me in grid["methods"]]

def remaining_runs(grid=GRID, seeds=None):
    done = set(finished_runs())
    return [k for k in all_runs(grid, seeds) if run_name(k[0], k[1], k[2], k[3], k[4]) not in done]

def estimate_hours(keys):
    # From the measured time of finished runs of the same method in this grid (no estimate until one run of a method is done).
    fin = list(finished_runs().values())
    if not fin: return None
    secs = pd.DataFrame(fin).groupby("method")["seconds"].mean().to_dict(); fallback = float(np.mean(list(secs.values())))
    return sum(secs.get(k[3], fallback) for k in keys) / 3600

_LOCK_FH = None
def acquire_lock():
    # Only one pilot, grid or check process at a time per outputs folder (review R10). The lock ends with the process.
    global _LOCK_FH
    import fcntl
    _LOCK_FH = open(OUT_DIR / ".run.lock", "w")
    try:
        fcntl.flock(_LOCK_FH, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        import errno
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            raise NotReady("another pilot, grid, check or archive is already running on this outputs folder. Let it finish or stop it first.")
        raise NotReady(f"this folder does not support file locking ({e}); keep the project on the Mac's own disk.")

def run_one(setting, mech, rate, method, seed, epochs, enc):
    tr, va, te = make_split(seed); M = mask_for(mech, rate, seed); ids, att = enc[setting]
    out = fit_predict(method, ids, att, Y, O, M, tr, te, va=va, seed=seed, epochs=epochs, bs=BS, lr=LR, lam=LAM)
    P, Q = out["P_te"], out["Q_te"]
    row = {c: np.nan for c in RESULT_COLUMNS}
    row.update(setting=setting, mech=mech, rate=str(rate), method=method, seed=seed, frac_hidden_train=float(M[tr].mean()), seconds=out["info"]["seconds"])
    for k, f in enumerate(FINDINGS):
        thr = best_f1_threshold(Y[va, k], out["P_va"][:, k])
        for name, val in evaluate(Y[te, k], P[:, k], val_thr=thr).items(): row[f"{f}_{name}"] = float(val)
    row["obs_head_auroc"] = float(roc_auc_score(O[te, PRIMARY_K], Q[:, PRIMARY_K])) if Q is not None else np.nan
    for s in STATES:
        sel = A[te, PRIMARY_K] == s
        row[f"{PRIMARY}_{s}_meanpred"] = float(P[sel, PRIMARY_K].mean()) if sel.any() else np.nan
    row.update(out["info"])
    assert set(row) == set(RESULT_COLUMNS), f"result row does not match RESULT_COLUMNS: {set(row) ^ set(RESULT_COLUMNS)}"
    name = run_name(setting, mech, rate, method, seed)
    import io
    buf = io.BytesIO(); np.savez(buf, P_te=P, Q_te=(Q if Q is not None else np.zeros((0,))), P_va=out["P_va"], te=te, va=va)
    atomic_write_bytes(RUNS_DIR / f"{name}.npz", buf.getvalue())         # predictions first ...
    _crash_here("between_files")
    atomic_write_text(RUNS_DIR / f"{name}.json", json.dumps({k: (None if (isinstance(v, float) and v != v) else v) for k, v in row.items()}),
                      crash_point="row_half_written")   # ... then the row that marks the run finished
    return row

def run_grid(seeds, until=None, limit=None, epochs=None):
    # Runs the remaining runs of the given seeds in a fixed order (seed, mechanism, setting, method). Returns "finished",
    # "time" (time limit reached) or "limit" (test limit reached). A stop at any moment loses at most the run in progress.
    epochs = chosen_epochs() if epochs is None else epochs
    prepare_results(epochs)
    keys = remaining_runs(GRID, seeds); h = estimate_hours(keys)
    print(f"{len(keys)} runs remaining for seeds {seeds}, {epochs} epochs" + (f", about {h:.1f} hours" if h else " (no time estimate until a run of each method has finished)"), flush=True)
    enc = {s: encode(text_of(s), key=s) for s in GRID["settings"]}
    n = 0
    for k in keys:
        _crash_here("before_run")
        if until and time.time() >= until:
            print("TIME LIMIT reached after the run in progress; stopping cleanly. The same command resumes here.", flush=True); return "time"
        t0 = time.time()
        row = run_one(*k, epochs, enc)
        n += 1
        rebuild_results_csv()
        left = len(remaining_runs(GRID, seeds))
        print(f"finished {k} in {time.time() - t0:.0f}s | {left} left for seeds {seeds} | {memory_line()}", flush=True)
        free_memory()
        if limit and n >= limit: return "limit"
    rebuild_results_csv()
    return "finished"

def status():
    print("pilot:", f"done, {chosen_epochs()} epochs" if PILOT_JSON.exists() else
          (f"{len(list(PILOT_DIR.glob('*__seed*.json')))} of 12 trainings done" if PILOT_DIR.exists() else "not started"))
    fin = finished_runs()
    for label, seeds in [("seed 0", [0]), ("seeds 1 to 4", [1, 2, 3, 4])]:
        keys = remaining_runs(GRID, seeds); h = estimate_hours(keys)
        print(f"{label}: {len(all_runs(GRID, seeds)) - len(keys)} of {len(all_runs(GRID, seeds))} runs done, {len(keys)} left"
              + (f", about {h:.1f} hours left" if h else ""))
    print("seed 0 approved for continuing:", SEED0_APPROVAL.exists())
    if CONFIG_JSON.exists():
        print("environment of this grid:", json.loads(CONFIG_JSON.read_text())["environment"])

