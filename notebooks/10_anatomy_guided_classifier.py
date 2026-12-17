# %% [markdown]
# # 10 — Anatomy-guided classifier: bone segmentation (Otsu + morphology) → joint-centred crop (Phase 10)
# Same classifier, training, augmentation and evaluation as notebook 09; the ONLY difference is the input:
# instead of the whole 192 mm field, each plane is cropped to a 128 mm (256 px) window centred on the knee joint,
# located from a bone mask (Otsu + morphology, no training).
#
# **Settings:** Accelerator = GPU T4 x2 · Internet ON.
# **Inputs:** same as notebook 09 (competition, notebook 06, Phase_7, Phase_8, Phase_8v2) and, optionally, notebook 09's
# output (`phase9_results.json`) for the side-by-side comparison at the end.
#
# First run: `QUICK = True` → bone masks + QC montage + 1 short epoch per variant. Check the montage
# (boxes on the joint?) before the full run.

# %%
import os, time, json, random, math, warnings
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score, f1_score
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.morphology import disk
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
INPUT = os.environ.get("KNEE_INPUT", "/kaggle/input")
OUT = os.environ.get("KNEE_OUT", "/kaggle/working")
COMP = f"{INPUT}/competitions/rsna-knee-abnormality-detection"

QUICK = True                      # True = speed/memory test only
VARIANTS = ["std", "n4std", "n4std_clahe"]   # cache variant, optionally + on-the-fly CLAHE
EPOCHS = 10
BATCH = 8                         # studies per forward pass (4 per T4), same as notebook 09
ACCUM = 1                         # 8 studies per optimiser step
LR = 2e-4
WD = 1e-4
SHIFT = 24                        # max random in-plane shift (px) for augmentation
PRETRAINED = os.environ.get("KNEE_PRETRAINED", "1") == "1"
N_BOOT = 1000
WORKERS = min(4, os.cpu_count() or 1)
SEED = 42

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
RELIABLE = ["ACL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "Baker's", "Fracture"]  # weak-label kappa ≥ 0.57 (Phase 7)
PLANES = ["S", "C", "A"]
CROP = 256                        # px = 128 mm at the 0.5 mm cache pixel
FULL = 384


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed_all(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
N_GPU = torch.cuda.device_count()
print("device", DEV, "| GPUs", N_GPU, "| QUICK", QUICK, "| variants", VARIANTS)

# %% [markdown]
# ## Inputs: splits, weak labels, expert labels, cache file locations

# %%
def find_file(name, root=f"{INPUT}/notebooks"):
    hits = [os.path.join(r, name) for r, _, fs in os.walk(root) if name in fs]
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}: attach the notebook that produced it")
    return sorted(hits)[0]


def find_cache(root=f"{INPUT}/notebooks"):
    """{variant: {StudyInstanceUID: path}} over all attached notebook-08 outputs."""
    paths = {"std": {}, "n4std": {}}
    for r, ds, fs in os.walk(root):
        base = os.path.basename(r)
        if base in paths:
            for f in fs:
                if f.endswith(".npz"):
                    paths[base][f[:-4]] = os.path.join(r, f)
            ds[:] = []
    return paths


splits = pd.read_csv(find_file("splits.csv"))
weak = pd.read_csv(find_file("weak_labels.csv"))
train_csv = pd.read_csv(f"{COMP}/train.csv")
expert = train_csv[train_csv[LABELS].notna().all(axis=1)].set_index("StudyInstanceUID")[LABELS].astype(int)
cache = find_cache()
print("splits", splits.shape, "| weak", weak.shape, "| expert", expert.shape,
      "| cache files:", {k: len(v) for k, v in cache.items()})

df = splits.merge(weak[["StudyInstanceUID"] + LABELS], on="StudyInstanceUID", how="left")
missing_cache = ~df.StudyInstanceUID.isin(cache["std"]) | ~df.StudyInstanceUID.isin(cache["n4std"])
print("studies without cache file:", int(missing_cache.sum()), "| without weak label:", int(df[LABELS[0]].isna().sum()))
df = df[~missing_cache & df[LABELS[0]].notna()].reset_index(drop=True)
print(df.split.value_counts().to_string())

# %% [markdown]
# ## Bone mask (Otsu + morphology) and joint-centred crop box per study and plane
# Fluid-sensitive fat-suppressed images: bone marrow is dark, inside a brighter body.
# 1. body = multi-Otsu lower threshold, closed, holes filled (dark marrow inside the body is filled in)
# 2. dark = body pixels below the Otsu threshold of the body; the body border is eroded (8 px = 4 mm) to drop the
#    suppressed subcutaneous fat rim; opening with a 6 px disk removes thin dark structures (tendons, ligaments, menisci)
# 3. bone = the 2 largest components (≥ 0.5% of the image)
# 4. Sagittal / coronal: joint line = row with the fewest bone pixels between the 20th and 80th percentile of the bone
#    mass along rows (femur above, tibia below); column centre = bone centroid. Axial: centre = bone centroid.
# 5. Fallback to the image centre when no bone is found (counted and reported).
# Computed on the mean of the 4 central slices of the `std` cache; the same box is used for both variants and all 16 slices.

# %%
def bone_mask(img):
    t = threshold_multiotsu(img, classes=3)[0]
    body = ndi.binary_fill_holes(ndi.binary_closing(img > t, structure=disk(5)))
    if body.sum() < 0.02 * img.size:
        return np.zeros_like(body)
    inner = ndi.binary_erosion(body, structure=disk(8))
    dark = inner & (img < threshold_otsu(img[body]))
    dark = ndi.binary_opening(dark, structure=disk(6))
    lab, n = ndi.label(dark)
    if n == 0:
        return np.zeros_like(dark)
    areas = ndi.sum(dark, lab, range(1, n + 1))
    keep = [i + 1 for i in np.argsort(areas)[::-1][:2] if areas[i] >= 0.005 * img.size]
    return np.isin(lab, keep)


def roi_box(img, plane):
    m = bone_mask(img)
    joint = np.nan
    if m.sum() == 0:
        c = (FULL / 2, FULL / 2); found = False
    else:
        ys, xs = np.nonzero(m)
        cx = float(xs.mean())
        if plane in ("S", "C"):
            prof = ndi.uniform_filter1d(m.sum(1).astype(float), 9)
            cum = np.cumsum(prof) / prof.sum()
            lo, hi = int(np.searchsorted(cum, 0.2)), int(np.searchsorted(cum, 0.8))
            joint = float(lo + np.argmin(prof[lo:hi + 1])) if hi > lo else float(ys.mean())
            c = (joint, cx)
        else:
            c = (float(ys.mean()), cx)
        found = True
    y0 = int(np.clip(round(c[0] - CROP / 2), 0, FULL - CROP))
    x0 = int(np.clip(round(c[1] - CROP / 2), 0, FULL - CROP))
    return dict(y0=y0, x0=x0, cy=c[0], cx=c[1], found=found, bone_frac=float(m.mean()), joint_row=joint), m


def central_mean(v):
    valid = [k for k in range(len(v)) if v[k].max() > 0]
    mid = valid[len(valid) // 2]
    return v[max(valid[0], mid - 2):min(valid[-1] + 1, mid + 2)].astype(np.float32).mean(0)


def study_boxes(study):
    z = np.load(cache["std"][study])
    out = []
    for p in PLANES:
        if p in z:
            b, _ = roi_box(central_mean(z[p]), p)
            out.append(dict(StudyInstanceUID=study, plane=p, **b))
    return out

# synthetic self-test: two dark "bones" separated by a gap at row ~200 inside a bright body with a dark fat rim
yy, xx = np.mgrid[:FULL, :FULL]
_img = np.zeros((FULL, FULL), np.float32)
_body = ((yy - 192) / 180) ** 2 + ((xx - 210) / 120) ** 2 < 1
_img[_body] = 140
_img[_body & ~ndi.binary_erosion(_body, structure=disk(6))] = 20                                # suppressed subcutaneous fat rim
_img[(((yy - 120) / 75) ** 2 + ((xx - 210) / 60) ** 2 < 1) & (yy < 194)] = 30     # femur, ends at row 194
_img[(((yy - 280) / 75) ** 2 + ((xx - 210) / 55) ** 2 < 1) & (yy > 206)] = 30     # tibia, starts at row 206
_img += np.random.default_rng(0).normal(0, 4, _img.shape)
_b, _m = roi_box(np.clip(_img, 0, 255), "C")
print("ROI self-test: joint row", _b["joint_row"], "(expected ~200) | centre col", round(_b["cx"]), "(expected ~210)",
      "| box y0, x0", _b["y0"], _b["x0"], "| components", ndi.label(_m)[1], "(expected 2)")

# %%
t0 = time.time()
ids = df.StudyInstanceUID.tolist()
rois = pd.DataFrame([r for rs in Parallel(n_jobs=os.cpu_count(), batch_size=32)(delayed(study_boxes)(s) for s in ids)
                     for r in rs])
rois.to_csv(f"{OUT}/rois.csv", index=False)
BOX = {(r.StudyInstanceUID, r.plane): (r.y0, r.x0) for r in rois.itertuples()}
print(f"boxes for {rois.StudyInstanceUID.nunique()} studies, {len(rois)} planes in {time.time() - t0:.0f} s")
print("bone found (%):", (rois.groupby("plane").found.mean() * 100).round(1).to_dict())
print("bone fraction of image, median:", rois.groupby("plane").bone_frac.median().round(3).to_dict())
print("crop centre offset from image centre (px), median |dy|, |dx|:",
      {p: (int((g.cy - FULL / 2).abs().median()), int((g.cx - FULL / 2).abs().median())) for p, g in rois.groupby("plane")})
print("box touching the image border (%):",
      (rois.assign(edge=rois.y0.isin([0, FULL - CROP]) | rois.x0.isin([0, FULL - CROP]))
           .groupby("plane").edge.mean() * 100).round(1).to_dict())

# %%
# QC montage: 8 random studies x 3 planes, bone mask in red, crop box in yellow
qc = list(np.random.default_rng(SEED).choice(ids, 8, replace=False))
fig, axes = plt.subplots(len(qc), 3, figsize=(9, 3 * len(qc)))
for i, s in enumerate(qc):
    z = np.load(cache["std"][s])
    for j, p in enumerate(PLANES):
        ax = axes[i, j]; ax.axis("off")
        if p not in z:
            continue
        sl = central_mean(z[p])
        b, m = roi_box(sl, p)
        ax.imshow(sl, cmap="gray")
        ax.imshow(np.ma.masked_where(~m, m), cmap="autumn", alpha=0.35)
        ax.add_patch(plt.Rectangle((b["x0"], b["y0"]), CROP, CROP, fill=False, ec="yellow", lw=1.5))
        if i == 0:
            ax.set_title(p)
plt.tight_layout(); plt.savefig(f"{OUT}/roi_check.png", dpi=60); plt.show()

# %% [markdown]
# ## Dataset and model (as notebook 09, plus the crop)

# %%
CLAHE = None


def clahe_u8(vol):
    global CLAHE
    if CLAHE is None:
        CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return np.stack([CLAHE.apply(s) for s in vol])


class KneeSet(torch.utils.data.Dataset):
    """Returns x uint8 (3 planes, 16, H, W), plane mask (3,), labels (12,)."""

    def __init__(self, frame, variant, train):
        self.f = frame.reset_index(drop=True)
        self.base = variant.replace("_clahe", "")
        self.clahe = variant.endswith("_clahe")
        self.train = train
        self.y = self.f[LABELS].values.astype(np.float32)

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        z = np.load(cache[self.base][self.f.StudyInstanceUID[i]])
        n_sl = next(z[k].shape[0] for k in PLANES if k in z)
        x = np.zeros((3, n_sl, CROP, CROP), np.uint8)
        present = np.zeros(3, np.float32)
        for j, p in enumerate(PLANES):
            if p in z:
                y0, x0 = BOX[(self.f.StudyInstanceUID[i], p)]
                v = np.ascontiguousarray(z[p][:, y0:y0 + CROP, x0:x0 + CROP])
                x[j] = clahe_u8(v) if self.clahe else v
                present[j] = 1
        if self.train:
            if random.random() < 0.5:            # other knee: mirror C and A left-right, reverse S slice order
                x[1] = x[1][:, :, ::-1]
                x[2] = x[2][:, :, ::-1]
                x[0] = x[0][::-1]
            dy, dx = np.random.randint(-SHIFT, SHIFT + 1, 2)
            x = np.roll(x, (dy, dx), axis=(2, 3))
            if dy > 0: x[:, :, :dy] = 0
            elif dy < 0: x[:, :, dy:] = 0
            if dx > 0: x[:, :, :, :dx] = 0
            elif dx < 0: x[:, :, :, dx:] = 0
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(present), torch.from_numpy(self.y[i])


class PlaneNet(nn.Module):
    def __init__(self, n_out=len(LABELS), pretrained=PRETRAINED):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        r.fc = nn.Identity()
        self.backbone = r
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(3 * 1024 + 3, n_out))

    def forward(self, x, present):
        # x: (B, 3, S, H, W) uint8; empty (all-zero) slices = padding
        B, P, S, H, W = x.shape
        x = x.float() / 255.0
        valid = (x.amax(dim=(3, 4)) > 0).float() * present[:, :, None]           # (B, P, S)
        xp = torch.cat([x[:, :, :1], x, x[:, :, -1:]], dim=2)                     # replicate ends
        x3 = torch.stack([xp[:, :, :-2], xp[:, :, 1:-1], xp[:, :, 2:]], dim=3)     # (B, P, S, 3, H, W)
        x3 = (x3 - 0.45) / 0.225
        f = self.backbone(x3.reshape(B * P * S, 3, H, W)).reshape(B, P, S, -1)   # (B, P, S, 512)
        m = valid[..., None]
        mean = (f * m).sum(2) / m.sum(2).clamp(min=1)
        mx = (f + (m - 1) * 1e4).amax(2) * (m.sum(2) > 0)
        feat = torch.cat([mean, mx], dim=-1).reshape(B, -1)                       # (B, 3*1024)
        return self.head(torch.cat([feat, present], dim=1))

# %% [markdown]
# ## Metrics (AUC, F1 at the val-optimal threshold, bootstrap CI of the macro-AUC gap)

# %%
def auc_or_nan(y, p):
    return roc_auc_score(y, p) if len(y) and 0 < y.sum() < len(y) else np.nan


def best_thresholds(y, p):
    th = {}
    for j, lab in enumerate(LABELS):
        cand = np.unique(np.quantile(p[:, j], np.linspace(0.01, 0.99, 99)))
        f1s = [f1_score(y[:, j], p[:, j] >= t, zero_division=0) for t in cand]
        th[lab] = float(cand[int(np.argmax(f1s))])
    return th


def metrics_table(y, p, th):
    rows = {}
    for j, lab in enumerate(LABELS):
        rows[lab] = dict(n=len(y), pos=int(y[:, j].sum()), auc=auc_or_nan(y[:, j], p[:, j]),
                         f1=f1_score(y[:, j], p[:, j] >= th[lab], zero_division=0) if len(y) else np.nan)
    t = pd.DataFrame(rows).T
    return t


def macro_auc(y, p, labels=LABELS):
    idx = [LABELS.index(l) for l in labels]
    if len(y) == 0:
        return np.nan
    return float(np.nanmean([auc_or_nan(y[:, j], p[:, j]) for j in idx]))


def boot_gap(y1, p1, y2, p2, labels, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    gaps, a1s, a2s = [], [], []
    for _ in range(n):
        i1 = rng.integers(0, len(y1), len(y1)); i2 = rng.integers(0, len(y2), len(y2))
        a1, a2 = macro_auc(y1[i1], p1[i1], labels), macro_auc(y2[i2], p2[i2], labels)
        a1s.append(a1); a2s.append(a2); gaps.append(a1 - a2)
    q = lambda v: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]
    return dict(internal_ci=q(a1s), external_ci=q(a2s), gap_ci=q(gaps))

# self-test of the metric helpers on random data
_y = (np.random.default_rng(0).random((200, 12)) < 0.3).astype(float)
_p = _y * 0.3 + np.random.default_rng(1).random((200, 12))
_th = best_thresholds(_y, _p)
print("metric self-test: macro AUC", round(macro_auc(_y, _p), 3), "| table shape", metrics_table(_y, _p, _th).shape,
      "| boot", boot_gap(_y, _p, _y, _p * 0.5 + 0.25, LABELS, n=50))

# %% [markdown]
# ## Training / inference loops

# %%
def loader(frame, variant, train):
    return torch.utils.data.DataLoader(KneeSet(frame, variant, train), batch_size=BATCH, shuffle=train,
                                       num_workers=WORKERS, pin_memory=(DEV == "cuda"), drop_last=train,
                                       persistent_workers=False)


@torch.no_grad()
def predict(model, frame, variant):
    model.eval()
    out = []
    for x, pr, _ in loader(frame, variant, False):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
            out.append(torch.sigmoid(model(x.to(DEV), pr.to(DEV)).float()).cpu().numpy())
    return np.concatenate(out)


def train_variant(variant, tr, va, epochs):
    seed_all(SEED)
    model = PlaneNet().to(DEV).to(memory_format=torch.channels_last) if DEV == "cuda" else PlaneNet()
    net = nn.DataParallel(model) if N_GPU > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    dl = loader(tr, variant, True)
    total = epochs * math.ceil(len(dl) / ACCUM)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=max(total, 1), pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEV == "cuda"))
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        net.train(); t0 = time.time(); losses = []
        opt.zero_grad()
        for k, (x, pr, y) in enumerate(dl):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEV == "cuda")):
                loss = F.binary_cross_entropy_with_logits(net(x.to(DEV), pr.to(DEV)).float(), y.to(DEV)) / ACCUM
            scaler.scale(loss).backward()
            if (k + 1) % ACCUM == 0 or k + 1 == len(dl):
                scaler.step(opt); scaler.update(); opt.zero_grad()
                if sched.last_epoch + 1 < total:
                    sched.step()
            losses.append(loss.item() * ACCUM)
        t_train = time.time() - t0
        pv = predict(net, va, variant)
        auc = macro_auc(va[LABELS].values, pv)
        mem = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else 0
        hist.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), val_macro_auc=auc, train_s=t_train,
                         val_s=time.time() - t0 - t_train))
        print(f"  [{variant}] epoch {ep + 1}/{epochs} loss {np.mean(losses):.4f} val macro AUC {auc:.4f} "
              f"train {t_train:.0f} s val {time.time() - t0 - t_train:.0f} s  max GPU mem {mem:.1f} GB")
        if auc > best:
            best = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)

# %% [markdown]
# ## Local smoke test of the whole loop (no data needed; runs only when no GPU is present)

# %%
if DEV == "cpu" and os.environ.get("KNEE_SMOKE") == "1":
    _m = PlaneNet(pretrained=False)
    _x = torch.randint(0, 255, (2, 3, 16, 64, 64), dtype=torch.uint8)
    _x[0, 2] = 0                                       # missing axial plane
    _x[1, 0, 12:] = 0                                  # 4 padded sagittal slices
    _pr = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.float32)
    print("forward", _m(_x, _pr).shape)

# %% [markdown]
# ## Run: train each variant, predict all evaluation studies, evaluate

# %%
tr = df[df.split == "train"]
va = df[df.split == "val"]
ev = df[df.split.isin(["internal_test", "external_test", "expert_eval_internal"])]
if QUICK:
    tr = tr.sample(min(200, len(tr)), random_state=SEED)
    va = va.sample(min(100, len(va)), random_state=SEED)
    ev = pd.concat([g.sample(min(100, len(g)), random_state=SEED) if n != "expert_eval_internal" else g
                    for n, g in ev.groupby("split")])
print("train", len(tr), "| val", len(va), "| eval", len(ev))

results, all_preds = {}, []
t_all = time.time()
for variant in VARIANTS:
    t0 = time.time()
    model, hist = train_variant(variant, tr, va, 1 if QUICK else EPOCHS)
    hist.to_csv(f"{OUT}/history_{variant}.csv", index=False)
    pv = predict(model, va, variant)
    th = best_thresholds(va[LABELS].values, pv)
    pe = predict(model, ev, variant)
    pred = pd.DataFrame(pe, columns=LABELS).assign(StudyInstanceUID=ev.StudyInstanceUID.values,
                                                   split=ev.split.values, variant=variant)
    all_preds.append(pred)
    if not QUICK:
        torch.save(model.state_dict(), f"{OUT}/model_{variant}.pt")
    results[variant] = dict(thresholds=th, minutes=round((time.time() - t0) / 60, 1),
                            best_val_macro_auc=float(hist.val_macro_auc.max()),
                            best_epoch=int(hist.val_macro_auc.idxmax()) + 1)
    print(f"[{variant}] done in {(time.time() - t0) / 60:.1f} min")
    if QUICK:
        full_train = df.split.eq("train").sum(); full_val = df.split.eq("val").sum()
        ep_min = hist.train_s.iloc[0] / len(tr) * full_train / 60 + hist.val_s.iloc[0] / len(va) * full_val / 60
        n_ev = df.split.isin(["internal_test", "external_test", "expert_eval_internal"]).sum()
        est = (ep_min * EPOCHS + hist.val_s.iloc[0] / len(va) * n_ev / 60) / 60
        print(f"  projection for the full run: {ep_min:.1f} min/epoch → {est:.1f} h per variant, "
              f"{est * len(VARIANTS):.1f} h for {len(VARIANTS)} variants")

preds = pd.concat(all_preds, ignore_index=True)
preds.to_csv(f"{OUT}/predictions.csv", index=False)
print(f"total {(time.time() - t_all) / 3600:.2f} h")

# %% [markdown]
# ## Results: per-label tables, macro AUC, site gap with bootstrap CI, expert-label check

# %%
weak_idx = df.set_index("StudyInstanceUID")
summary = {}
for variant in VARIANTS:
    p = preds[preds.variant == variant].set_index("StudyInstanceUID")
    th = results[variant]["thresholds"]
    out = {}
    sets = {}
    for name in ["internal_test", "external_test"]:
        ids = p.index[p.split == name]
        sets[name] = (weak_idx.loc[ids, LABELS].values.astype(float), p.loc[ids, LABELS].values)
    ids_int = p.index[p.split == "expert_eval_internal"]
    ids_ext = [s for s in p.index[p.split == "external_test"] if s in expert.index]
    sets["expert_internal"] = (expert.loc[ids_int, LABELS].values.astype(float), p.loc[ids_int, LABELS].values)
    sets["expert_external"] = (expert.loc[ids_ext, LABELS].values.astype(float), p.loc[ids_ext, LABELS].values)

    tabs = {n: metrics_table(y, pp, th) for n, (y, pp) in sets.items()}
    per_label = pd.DataFrame({
        "AUC_int": tabs["internal_test"].auc, "AUC_ext": tabs["external_test"].auc,
        "gap": tabs["internal_test"].auc - tabs["external_test"].auc,
        "F1_int": tabs["internal_test"].f1, "F1_ext": tabs["external_test"].f1,
        "AUC_expert_int": tabs["expert_internal"].auc,
        "pos_int": tabs["internal_test"].pos, "pos_ext": tabs["external_test"].pos}).astype(float).round(3)
    print(f"\n=== {variant} (best epoch {results[variant]['best_epoch']}, val macro AUC "
          f"{results[variant]['best_val_macro_auc']:.3f}) ===")
    print(per_label.to_string())
    for lab_set, labs in [("all12", LABELS), ("reliable7", RELIABLE)]:
        mi, me = macro_auc(*sets["internal_test"], labs), macro_auc(*sets["external_test"], labs)
        ci = boot_gap(*sets["internal_test"], *sets["external_test"], labs, n=50 if QUICK else N_BOOT)
        mx = macro_auc(*sets["expert_internal"], labs)
        mxe = macro_auc(*sets["expert_external"], labs) if len(ids_ext) else np.nan
        f1i = float(tabs["internal_test"].loc[labs, "f1"].mean()); f1e = float(tabs["external_test"].loc[labs, "f1"].mean())
        out[lab_set] = dict(auc_internal=round(mi, 3), auc_external=round(me, 3), gap=round(mi - me, 3), **ci,
                            f1_internal=round(f1i, 3), f1_external=round(f1e, 3),
                            auc_expert_internal=round(mx, 3), auc_expert_external_n9=round(float(mxe), 3))
        print(f"macro {lab_set}: AUC internal {mi:.3f} {ci['internal_ci']} | external {me:.3f} {ci['external_ci']} | "
              f"gap {mi - me:+.3f} {ci['gap_ci']} | F1 int {f1i:.3f} ext {f1e:.3f} | "
              f"expert-label AUC internal (n={len(ids_int)}) {mx:.3f}, external (n={len(ids_ext)}) {mxe:.3f}")
    # per pseudo-site (site_fine) macro AUC on the test sets
    site = df.set_index("StudyInstanceUID").site_fine
    rows = []
    for name in ["internal_test", "external_test"]:
        ids = p.index[p.split == name]
        for s, g in pd.Series(ids, index=ids).groupby(site.loc[ids].values):
            if len(g) >= 30:
                rows.append(dict(split=name, site=s, n=len(g),
                                 macro_auc=round(macro_auc(weak_idx.loc[g, LABELS].values.astype(float),
                                                           p.loc[g, LABELS].values), 3)))
    site_tab = pd.DataFrame(rows)
    print("macro AUC per site_fine (n ≥ 30):\n", site_tab.to_string(index=False))
    summary[variant] = dict(results[variant], macro=out, per_label=per_label.to_dict(),
                            per_site=site_tab.to_dict("records"))

comp = pd.DataFrame({v: {f"{k}_{m}": summary[v]["macro"][k][m] for k in ["all12", "reliable7"]
                         for m in ["auc_internal", "auc_external", "gap", "auc_expert_internal"]} for v in VARIANTS})
print("\n=== variant comparison ===\n", comp.to_string())
json.dump(dict(quick=QUICK, epochs=EPOCHS, crop_px=CROP, variants=VARIANTS, n_train=len(tr), n_val=len(va), summary=summary),
          open(f"{OUT}/phase10_results.json", "w"), indent=1, default=str)
print("saved phase10_results.json, predictions.csv")

# %% [markdown]
# ## Baseline (notebook 09) vs anatomy-guided crop (this notebook), if notebook 09's output is attached

# %%
try:
    p9 = json.load(open(find_file("phase9_results.json")))
    if p9.get("quick"):
        print("attached phase9_results.json is from a QUICK run → comparison not meaningful")
    rows = []
    for v in VARIANTS:
        if v not in p9["summary"]:
            continue
        for ls in ["all12", "reliable7"]:
            b, a = p9["summary"][v]["macro"][ls], summary[v]["macro"][ls]
            rows.append(dict(variant=v, labels=ls,
                             base_int=b["auc_internal"], crop_int=a["auc_internal"],
                             base_ext=b["auc_external"], crop_ext=a["auc_external"],
                             base_gap=b["gap"], crop_gap=a["gap"],
                             base_gap_ci=b["gap_ci"], crop_gap_ci=a["gap_ci"],
                             base_expert=b["auc_expert_internal"], crop_expert=a["auc_expert_internal"]))
    print(pd.DataFrame(rows).to_string(index=False))
except FileNotFoundError as e:
    print("no comparison:", e)
