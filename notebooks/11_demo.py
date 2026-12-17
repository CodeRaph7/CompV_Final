# %% [markdown]
# # 11 — Demo: one knee study through the whole pipeline
# For the presentation. No training: it loads the trained models of notebooks 09 (full image) and 10 (joint crop).
#
# **Settings:** Accelerator None (CPU is enough) · Internet OFF is fine.
# **Inputs:** competition, notebook 06 (splits), Phase_7 (weak labels), Phase_8 + Phase_8v2 (cache), phase_9 and phase_10
# (trained models, results, crop boxes).
#
# Shows, for one study from a seen site and one from an unseen site:
# 1. the radiology report and its labels (report-derived, and expert labels when they exist)
# 2. raw DICOM vs preprocessed (std, n4std) middle slice in the 3 planes
# 3. the Otsu bone mask and the 128 mm joint crop
# 4. the 12 predicted probabilities of the full-image model and the crop model, against the labels
#
# Set `STUDIES` to choose other studies; by default one expert-labelled study per test set is picked.

# %%
import os, json, textwrap, warnings
import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torchvision
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.morphology import disk

warnings.filterwarnings("ignore")
INPUT = os.environ.get("KNEE_INPUT", "/kaggle/input")
OUT = os.environ.get("KNEE_OUT", "/kaggle/working")
COMP = f"{INPUT}/competitions/rsna-knee-abnormality-detection"
IMG = f"{COMP}/train_series"
VARIANT = "std"                    # model variant to demo (std, n4std or n4std_clahe without CLAHE here → use std or n4std)
STUDIES = None                     # e.g. ["1.2.840...", "1.2.840..."]; None = automatic choice
SEED = 42

LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
PLANES = ["S", "C", "A"]
PLANE_NAME = {"S": "Sagittal", "C": "Coronal", "A": "Axial"}
FULL, CROP = 384, 256

# %% [markdown]
# ## Find the inputs

# %%
def find_all(name, root=f"{INPUT}/notebooks"):
    return sorted(os.path.join(r, name) for r, _, fs in os.walk(root) if name in fs)


def find_one(name):
    hits = find_all(name)
    if not hits:
        raise FileNotFoundError(f"{name} not found: attach the notebook that produced it")
    return hits[0]


def find_cache(root=f"{INPUT}/notebooks"):
    paths = {"std": {}, "n4std": {}}
    for r, ds, fs in os.walk(root):
        if os.path.basename(r) in paths:
            for f in fs:
                if f.endswith(".npz"):
                    paths[os.path.basename(r)][f[:-4]] = os.path.join(r, f)
            ds[:] = []
    return paths


dir9 = os.path.dirname(find_one("phase9_results.json"))
dir10 = os.path.dirname(find_one("phase10_results.json"))
res9, res10 = json.load(open(f"{dir9}/phase9_results.json")), json.load(open(f"{dir10}/phase10_results.json"))
splits = pd.read_csv(find_one("splits.csv")).set_index("StudyInstanceUID")
weak = pd.read_csv(find_one("weak_labels.csv")).set_index("StudyInstanceUID")
train = pd.read_csv(f"{COMP}/train.csv").set_index("StudyInstanceUID")
expert = train[train[LABELS].notna().all(axis=1)][LABELS].astype(int)
rois = pd.read_csv(f"{dir10}/rois.csv")
BOX = {(r.StudyInstanceUID, r.plane): (int(r.y0), int(r.x0)) for r in rois.itertuples()}
cidx = pd.concat([pd.read_csv(f) for f in find_all("cache_index_shard0.csv") + find_all("cache_index_shard1.csv")])
cache = find_cache()
print("models:", dir9, "|", dir10, "| cache files:", {k: len(v) for k, v in cache.items()}, "| crop boxes:", len(rois))

# %% [markdown]
# ## Models (same architecture as notebooks 09 and 10)

# %%
class PlaneNet(nn.Module):
    def __init__(self, n_out=len(LABELS)):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        r.fc = nn.Identity()
        self.backbone = r
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(3 * 1024 + 3, n_out))

    def forward(self, x, present):
        B, P, S, H, W = x.shape
        x = x.float() / 255.0
        valid = (x.amax(dim=(3, 4)) > 0).float() * present[:, :, None]
        xp = torch.cat([x[:, :, :1], x, x[:, :, -1:]], dim=2)
        x3 = torch.stack([xp[:, :, :-2], xp[:, :, 1:-1], xp[:, :, 2:]], dim=3)
        x3 = (x3 - 0.45) / 0.225
        f = self.backbone(x3.reshape(B * P * S, 3, H, W)).reshape(B, P, S, -1)
        m = valid[..., None]
        mean = (f * m).sum(2) / m.sum(2).clamp(min=1)
        mx = (f + (m - 1) * 1e4).amax(2) * (m.sum(2) > 0)
        return self.head(torch.cat([torch.cat([mean, mx], dim=-1).reshape(B, -1), present], dim=1))


def load_model(d):
    m = PlaneNet()
    m.load_state_dict(torch.load(f"{d}/model_{VARIANT}.pt", map_location="cpu"))
    return m.eval()


model_full, model_crop = load_model(dir9), load_model(dir10)
th_full, th_crop = res9["summary"][VARIANT]["thresholds"], res10["summary"][VARIANT]["thresholds"]
print("loaded", VARIANT, "models from notebooks 09 and 10")

# %% [markdown]
# ## Helpers: inputs, raw DICOM slice, bone mask

# %%
def study_tensor(study, crop):
    z = np.load(cache[VARIANT][study])
    size = CROP if crop else FULL
    x = np.zeros((3, 16, size, size), np.uint8); present = np.zeros(3, np.float32)
    for j, p in enumerate(PLANES):
        if p in z:
            v = z[p]
            if crop:
                y0, x0 = BOX[(study, p)]
                v = v[:, y0:y0 + CROP, x0:x0 + CROP]
            x[j] = v; present[j] = 1
    return torch.from_numpy(x)[None], torch.from_numpy(present)[None]


@torch.no_grad()
def predict(study):
    pf = torch.sigmoid(model_full(*study_tensor(study, False)))[0].numpy()
    pc = torch.sigmoid(model_crop(*study_tensor(study, True)))[0].numpy()
    return pf, pc


def raw_slice(study, plane):
    """Raw DICOM slice matching cached slice 8 of this plane (sorted by patient position, as in the pipeline)."""
    r = cidx[(cidx.StudyInstanceUID == study) & (cidx.plane.astype(str).str[0].str.upper() == plane)]
    if not len(r):
        return None
    r = r.iloc[0]
    d = f"{IMG}/{study}/{r.SeriesInstanceUID}"
    dss = [pydicom.dcmread(f"{d}/{f}", stop_before_pixels=True) for f in os.listdir(d)]
    iop = np.array(dss[0].ImageOrientationPatient, float)
    ax = int(np.argmax(np.abs(np.cross(iop[:3], iop[3:]))))
    files = sorted(os.listdir(d), key=lambda f: float(pydicom.dcmread(f"{d}/{f}", stop_before_pixels=True).ImagePositionPatient[ax]))
    k = int(r.first_slice) + min(8, int(r.n_valid) - 1)
    return pydicom.dcmread(f"{d}/{files[k]}").pixel_array.astype(np.float32)


def bone_mask(img):
    t = threshold_multiotsu(img, classes=3)[0]
    body = ndi.binary_fill_holes(ndi.binary_closing(img > t, structure=disk(5)))
    if body.sum() < 0.02 * img.size:
        return np.zeros_like(body)
    dark = ndi.binary_erosion(body, structure=disk(8)) & (img < threshold_otsu(img[body]))
    dark = ndi.binary_opening(dark, structure=disk(6))
    lab, n = ndi.label(dark)
    if n == 0:
        return np.zeros_like(dark)
    areas = ndi.sum(dark, lab, range(1, n + 1))
    keep = [i + 1 for i in np.argsort(areas)[::-1][:2] if areas[i] >= 0.005 * img.size]
    return np.isin(lab, keep)


def central_mean(v):
    valid = [k for k in range(len(v)) if v[k].max() > 0]
    mid = valid[len(valid) // 2]
    return v[max(valid[0], mid - 2):min(valid[-1] + 1, mid + 2)].astype(np.float32).mean(0)


def show(img, ax, title=None):
    lo, hi = np.percentile(img, [1, 99.5])
    ax.imshow(np.clip((img - lo) / (hi - lo + 1e-6), 0, 1), cmap="gray"); ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)

# %% [markdown]
# ## Choose the demo studies

# %%
if STUDIES is None:
    rng = np.random.default_rng(SEED)
    full_set = [s for s in expert.index if s in cache[VARIANT] and s in splits.index]
    internal = [s for s in full_set if splits.loc[s, "split"] == "expert_eval_internal"]
    external = [s for s in full_set if splits.loc[s, "split"] == "external_test"]
    STUDIES = [rng.choice(internal)] + ([rng.choice(external)] if external else [])
for s in STUDIES:
    print(s, "|", splits.loc[s, "split"], "|", splits.loc[s, "site_fine"], "| expert labels:", s in expert.index)

# %% [markdown]
# ## The demo

# %%
def demo(study):
    sp = splits.loc[study]
    kind = "UNSEEN site (held-out language)" if sp.split == "external_test" else "SEEN site (training language)"
    print("=" * 100)
    print(f"Study {study}\nSite: {sp.site_fine}  →  {kind}\n")
    rep = str(train.loc[study, "Report"]) if "Report" in train.columns else ""
    print("Radiology report (first 700 characters):")
    print(textwrap.fill(rep[:700] + (" …" if len(rep) > 700 else ""), 110), "\n")

    z_std, z_n4 = np.load(cache["std"][study]), np.load(cache["n4std"][study])
    planes = [p for p in PLANES if p in z_std]

    # 1. raw vs preprocessed
    fig, axes = plt.subplots(len(planes), 3, figsize=(10, 3.3 * len(planes)))
    axes = np.atleast_2d(axes)
    for i, p in enumerate(planes):
        raw = raw_slice(study, p)
        if raw is not None:
            show(raw, axes[i, 0], f"{PLANE_NAME[p]} – raw DICOM" if i == 0 else None)
        else:
            axes[i, 0].axis("off")
        show(z_std[p][8].astype(np.float32), axes[i, 1], "std (resampled + standardised)" if i == 0 else None)
        show(z_n4[p][8].astype(np.float32), axes[i, 2], "n4std (+ N4 bias correction)" if i == 0 else None)
        axes[i, 0].text(-0.04, 0.5, PLANE_NAME[p], transform=axes[i, 0].transAxes, rotation=90, ha="right", va="center")
    fig.suptitle("Step 1 – preprocessing", fontsize=13, x=0.02, ha="left"); plt.tight_layout(); plt.show()

    # 2. bone mask and crop
    fig, axes = plt.subplots(1, len(planes), figsize=(4 * len(planes), 4.2))
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, planes):
        sl = central_mean(z_std[p]); m = bone_mask(sl)
        show(sl, ax, PLANE_NAME[p])
        ax.imshow(np.ma.masked_where(~m, m), cmap="autumn", alpha=0.35)
        y0, x0 = BOX[(study, p)]
        ax.add_patch(plt.Rectangle((x0, y0), CROP, CROP, fill=False, ec="yellow", lw=2))
    fig.suptitle("Step 2 – Otsu bone mask (red) → 128 mm crop around the joint (yellow)", fontsize=13, x=0.02, ha="left")
    plt.tight_layout(); plt.show()

    # 3. predictions
    pf, pc = predict(study)
    has_exp = study in expert.index
    truth = expert.loc[study] if has_exp else weak.loc[study, LABELS].astype(int)
    tab = pd.DataFrame({
        "report label": weak.loc[study, LABELS].astype(int).values,
        "expert label": expert.loc[study].values if has_exp else ["–"] * len(LABELS),
        "p full image": pf.round(2), "p joint crop": pc.round(2),
        "full says": ["YES" if pf[j] >= th_full[l] else "no" for j, l in enumerate(LABELS)],
        "crop says": ["YES" if pc[j] >= th_crop[l] else "no" for j, l in enumerate(LABELS)],
    }, index=LABELS)
    print("Step 3 – model predictions (YES = probability above the threshold chosen on validation)")
    print(tab.to_string(), "\n")
    hit_f = sum((tab["full says"] == "YES").astype(int).values == truth.values)
    hit_c = sum((tab["crop says"] == "YES").astype(int).values == truth.values)
    print(f"Correct calls vs {'expert' if has_exp else 'report'} labels: full image {hit_f}/12 · joint crop {hit_c}/12")

    fig, ax = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(LABELS))
    ax.bar(x - 0.2, pf, 0.4, label="full image", color="#8FA3B0")
    ax.bar(x + 0.2, pc, 0.4, label="joint crop", color="#E4572E")
    for j, l in enumerate(LABELS):
        if truth.iloc[j] == 1:
            ax.text(j, 1.02, "●", ha="center", color="#2A9D8F", fontsize=12)
    ax.set_xticks(x, LABELS, rotation=35, ha="right"); ax.set_ylim(0, 1.1); ax.set_ylabel("predicted probability")
    ax.set_title(f"Step 3 – predictions  (green dot = present per {'expert' if has_exp else 'report'} label)", loc="left")
    ax.legend(frameon=False, loc="upper right"); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.show()


for s in STUDIES:
    demo(s)
