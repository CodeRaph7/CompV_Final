# %% [markdown]
# # 04 — Preprocessing pipeline (Phase 4)
# Needs only the competition attached (no notebook-02 output). Internet ON is needed once if
# SimpleITK is not installed (`pip install SimpleITK`).
#
# Order of steps (each one switchable, because the study compares preprocessing variants):
# 1. load all slices, apply RescaleSlope/Intercept, sort by ImagePositionPatient (fixed patient axis)
# 2. in-plane resample to a common pixel size, centre crop/pad to a fixed matrix
# 3. N4 bias-field correction (field estimated on an in-plane shrunk copy, applied at full resolution)
# 4. per-series intensity standardisation (percentile clip on foreground -> [0, 1])
# 5. optional CLAHE per slice
#
# Demo at the end: 9 series (3 planes x different manufacturers), stage-by-stage montage,
# timings, and foreground intensity histograms before/after standardisation.

# %%
import os, time, json, random, warnings, subprocess, sys
import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.exposure import equalize_adapthist
from skimage.filters import threshold_multiotsu
try:
    import SimpleITK as sitk
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "SimpleITK"], check=True)
    import SimpleITK as sitk

warnings.filterwarnings("ignore")
COMP = "/kaggle/input/competitions/rsna-knee-abnormality-detection"
IMG = f"{COMP}/train_series"
OUT = "/kaggle/working"
SEED = 42
random.seed(SEED); np.random.seed(SEED)

CFG = dict(
    target_px=0.375,           # mm. FOV table (24,371 series): 0.375 mm x 512 px = 192 mm window fits 95.1% of series;
    out_size=512,              # 0.3125 x 576 fits 88%, 0.4375 x 448 fits 95.4% but loses more detail
    n4_shrink=8,               # in-plane shrink for the bias-field estimate (8 is ~2.4x faster than 4 on a 30x512x512 test volume)
    n4_iters=[30, 20, 10],     # iterations per resolution level
    lo_pct=1.0,                # background floor: percentile of the whole volume
    hi_pct=99.5,               # robust maximum: percentile of body voxels (multi-Otsu lower threshold)
    clahe_clip=0.01,
    clahe_kernel_frac=1 / 8,
)
STEPS = dict(resample=True, n4=True, standardise=True, clahe=False)

# %% [markdown]
# ## Pipeline functions

# %%
def load_series(study, ser):
    """Return volume (slices, rows, cols) float32 in sorted order + metadata."""
    d = f"{IMG}/{study}/{ser}"
    dss = [pydicom.dcmread(f"{d}/{f}") for f in os.listdir(d)]
    iop = np.array(dss[0].ImageOrientationPatient, float)
    normal = np.cross(iop[:3], iop[3:])
    ax = int(np.argmax(np.abs(normal)))                     # 0 = x (sagittal), 1 = y (coronal), 2 = z (axial)
    ipp = np.array([[float(v) for v in ds.ImagePositionPatient] for ds in dss])
    order = np.argsort(ipp[:, ax], kind="stable")           # fixed patient axis, never InstanceNumber
    vol = np.stack([
        dss[i].pixel_array.astype(np.float32) * float(getattr(dss[i], "RescaleSlope", 1) or 1)
        + float(getattr(dss[i], "RescaleIntercept", 0) or 0)
        for i in order])
    proj = ipp[order] @ normal
    gap = float(np.median(np.abs(np.diff(proj)))) if len(proj) > 1 else np.nan
    ds0 = dss[order[0]]
    meta = dict(
        plane=["Sagittal", "Coronal", "Axial"][ax], axis=ax,
        px_row=float(ds0.PixelSpacing[0]), px_col=float(ds0.PixelSpacing[1]),
        slice_gap=gap, shape=tuple(vol.shape),
        manufacturer=str(getattr(ds0, "Manufacturer", "?")),
        laterality=str(getattr(ds0, "Laterality", "")),
    )
    return vol, meta


def fit_center(vol, size, fill):
    """Centre crop / pad the in-plane dims to size x size."""
    S, H, W = vol.shape
    out = np.full((S, size, size), fill, vol.dtype)
    ys, xs = max(0, (H - size) // 2), max(0, (W - size) // 2)
    yd, xd = max(0, (size - H) // 2), max(0, (size - W) // 2)
    h, w = min(H, size), min(W, size)
    out[:, yd:yd + h, xd:xd + w] = vol[:, ys:ys + h, xs:xs + w]
    return out


def resample_inplane(vol, meta, cfg):
    fov = (vol.shape[1] * meta["px_row"], vol.shape[2] * meta["px_col"])
    px_t = max(cfg["target_px"], max(fov) / cfg["out_size"])    # FOV larger than the window -> coarser pixels, no cropping
    zr, zc = meta["px_row"] / px_t, meta["px_col"] / px_t
    v = vol
    if zr < 1 or zc < 1:                                    # downsampling: anti-alias first
        v = ndi.gaussian_filter(v, (0, 0.5 / min(zr, 1.0), 0.5 / min(zc, 1.0)))
    v = ndi.zoom(v, (1, zr, zc), order=1)
    fill = float(np.median(np.concatenate([v[:, :8, :8].ravel(), v[:, :8, -8:].ravel(),
                                           v[:, -8:, :8].ravel(), v[:, -8:, -8:].ravel()])))   # background level, not the minimum
    info = dict(fov_mm=fov, px_eff=px_t, rescaled_to_fit=bool(px_t > cfg["target_px"] + 1e-9),
                padded=bool(min(fov) < cfg["out_size"] * px_t - 1e-6))
    return fit_center(v, cfg["out_size"], fill), info


def n4_correct(vol, meta, cfg):
    """N4 on a positive-shifted copy. Returns (corrected volume, log-bias std). Falls back to input on failure."""
    try:
        v = vol - vol.min() + 1.0
        img = sitk.GetImageFromArray(v)                      # array axes (slice, row, col) -> sitk (x=col, y=row, z=slice)
        px = meta.get("px_eff", cfg["target_px"])
        img.SetSpacing((px, px, max(meta["slice_gap"], 0.1)))
        mask = sitk.OtsuThreshold(img, 0, 1, 200)            # foreground = 1
        s = cfg["n4_shrink"]
        small, small_mask = sitk.Shrink(img, [s, s, 1]), sitk.Shrink(mask, [s, s, 1])
        corr = sitk.N4BiasFieldCorrectionImageFilter()
        corr.SetMaximumNumberOfIterations(cfg["n4_iters"])
        corr.Execute(small, small_mask)
        log_bias_small = corr.GetLogBiasFieldAsImage(small)  # evaluate the field on the shrunk grid (fast) ...
        log_bias = sitk.Resample(log_bias_small, img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)  # ... then upsample
        out = sitk.GetArrayFromImage(img / sitk.Exp(log_bias)).astype(np.float32)
        return out, float(np.std(sitk.GetArrayFromImage(log_bias)))
    except Exception as e:
        print("N4 failed:", type(e).__name__, e)
        return vol, float("nan")


def foreground(vol):
    """Body mask: lower threshold of a 3-class multi-Otsu (background | tissue | bright fluid).
    (Plain Otsu isolates only bright fluid and crushed all other tissue to 0 in the first demo run.)"""
    t = threshold_multiotsu(vol.ravel()[::7], classes=3)[0]
    return vol > t


def standardise(vol, cfg):
    body = foreground(vol)
    lo = np.percentile(vol, cfg["lo_pct"])                 # background floor
    hi = np.percentile(vol[body], cfg["hi_pct"])           # robust maximum of the body
    return np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)


def clahe(vol, cfg):
    k = max(8, int(vol.shape[1] * cfg["clahe_kernel_frac"]))
    return np.stack([equalize_adapthist(s, kernel_size=k, clip_limit=cfg["clahe_clip"]) for s in vol]).astype(np.float32)


def preprocess(study, ser, steps=STEPS, cfg=CFG, keep_stages=False):
    t = {}; stages = {}
    t0 = time.time(); vol, meta = load_series(study, ser); t["load"] = time.time() - t0
    stages["raw"] = vol
    if steps["resample"]:
        t0 = time.time(); vol, info = resample_inplane(vol, meta, cfg); meta.update(info); t["resample"] = time.time() - t0
        stages["resampled"] = vol
    if steps["n4"]:
        t0 = time.time(); vol, meta["n4_logbias_std"] = n4_correct(vol, meta, cfg); t["n4"] = time.time() - t0
        stages["n4"] = vol
    if steps["standardise"]:
        t0 = time.time(); vol = standardise(vol, cfg); t["standardise"] = time.time() - t0
        stages["standardised"] = vol
    if steps["clahe"]:
        t0 = time.time(); vol = clahe(vol, cfg); t["clahe"] = time.time() - t0
        stages["clahe"] = vol
    meta["timings_s"] = {k: round(v, 2) for k, v in t.items()}
    return (vol, meta, stages) if keep_stages else (vol, meta)

# %% [markdown]
# ## Self-test on a synthetic volume (no data needed)

# %%
rng = np.random.default_rng(0)
yy, xx = np.mgrid[:200, :200]
blob = (((yy - 100) ** 2 + (xx - 100) ** 2) < 60 ** 2).astype(np.float32)
field = 1 + 0.6 * (xx / 200.0)                                # smooth left-to-right bias
fake = np.stack([100 * blob * field + rng.normal(0, 3, blob.shape) for _ in range(12)]).astype(np.float32)
fake_meta = dict(px_row=0.4, px_col=0.4, slice_gap=3.5)
f1, _ = resample_inplane(fake, fake_meta, CFG)
f2, lb = n4_correct(f1, fake_meta, CFG)
f3 = standardise(f2, CFG)
f4 = clahe(f3, CFG)
print("shapes", fake.shape, f1.shape, f4.shape, "| std logbias", round(lb, 3))
c = CFG["out_size"] // 2                                      # probe relative to the centre of the circle
left, right = f1[:, c, c - 50:c - 30].mean(), f1[:, c, c + 30:c + 50].mean()
left2, right2 = f2[:, c, c - 50:c - 30].mean(), f2[:, c, c + 30:c + 50].mean()
print("right/left intensity ratio before N4:", round(right / left, 2), "after:", round(right2 / left2, 2))
print("range after standardise:", f3.min(), f3.max(), "| after CLAHE:", f4.min(), f4.max())

# %% [markdown]
# ## Demo on real series

# %%
series = pd.read_csv(f"{COMP}/train_series.csv")

def head_info(study, ser):
    d = f"{IMG}/{study}/{ser}"
    files = sorted(os.listdir(d))
    ds = pydicom.dcmread(f"{d}/{files[0]}", stop_before_pixels=True)
    return dict(n_files=len(files), rows=int(ds.Rows), px=float(ds.PixelSpacing[0]),
                manu=str(getattr(ds, "Manufacturer", "?")))

cand = (series[series.Fluid_Sensitive == 1].groupby("Anatomical_Plane", group_keys=False)
        .apply(lambda g: g.sample(40, random_state=SEED)).reset_index(drop=True))
cand = pd.concat([cand, pd.DataFrame([head_info(s, r) for s, r in zip(cand.StudyInstanceUID, cand.SeriesInstanceUID)])], axis=1)
cand = cand[(cand.rows <= 640) & (cand.n_files <= 60)]                  # keep the demo light
demo = cand.drop_duplicates(["Anatomical_Plane", "manu"]).groupby("Anatomical_Plane").head(3)
print(demo[["Anatomical_Plane", "manu", "rows", "px", "n_files"]].to_string())

# %%
res, vols = [], []
for _, r in demo.iterrows():
    v, m, st = preprocess(r.StudyInstanceUID, r.SeriesInstanceUID, steps=dict(STEPS, clahe=True), keep_stages=True)
    m.update(StudyInstanceUID=r.StudyInstanceUID, SeriesInstanceUID=r.SeriesInstanceUID)
    res.append(m); vols.append((r, st))
    print(m["plane"], m["manufacturer"][:18], m["shape"], "px", round(m["px_row"], 3), "FOV", tuple(round(x) for x in m["fov_mm"]),
          "fit" if m["rescaled_to_fit"] else "", "pad" if m["padded"] else "", "N4 std", round(m["n4_logbias_std"], 3), m["timings_s"])

# %%
cols = ["raw", "resampled", "n4", "standardised", "clahe"]
fig, axes = plt.subplots(len(vols), len(cols), figsize=(3 * len(cols), 3 * len(vols)))
for i, (r, st) in enumerate(vols):
    for j, c in enumerate(cols):
        im = st[c][len(st[c]) // 2]
        lo, hi = np.percentile(im, [1, 99.5])
        axes[i, j].imshow(np.clip((im - lo) / (hi - lo + 1e-6), 0, 1), cmap="gray")
        axes[i, j].axis("off")
        if i == 0:
            axes[i, j].set_title(c)
    axes[i, 0].text(-0.05, 0.5, f"{r.Anatomical_Plane}\n{r.manu[:12]}", transform=axes[i, 0].transAxes,
                    ha="right", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/preproc_montage.png", dpi=70); plt.show()

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for r, st in vols:
    for a, key in zip(ax, ["raw", "standardised"]):
        v = st[key]; fg = v[foreground(v)]
        a.hist(fg, bins=100, density=True, histtype="step", range=(np.percentile(fg, 0.5), np.percentile(fg, 99.5)))
ax[0].set_title("foreground intensities, raw"); ax[1].set_title("after standardisation")
plt.tight_layout(); plt.savefig(f"{OUT}/preproc_hist.png", dpi=70); plt.show()

# %%
tm = pd.DataFrame([m["timings_s"] for m in res])
print("mean seconds per series:\n", tm.mean().round(2))
print("series rescaled to fit:", sum(m["rescaled_to_fit"] for m in res), "padded:", sum(m["padded"] for m in res), "of", len(res))
json.dump(dict(cfg=CFG, steps=STEPS, series=res), open(f"{OUT}/phase4_demo.json", "w"), indent=1, default=str)
print("saved phase4_demo.json")

# %% [markdown]
# ## Field-of-view coverage over ALL 24,371 series (headers only, a few minutes)
# Chooses target_px / out_size from data: fraction of series whose FOV fits without cropping.

# %%
from joblib import Parallel, delayed

def fov_of(study, ser):
    d = f"{IMG}/{study}/{ser}"
    ds = pydicom.dcmread(f"{d}/{sorted(os.listdir(d))[0]}", stop_before_pixels=True)
    return dict(StudyInstanceUID=study, SeriesInstanceUID=ser, rows=int(ds.Rows), cols=int(ds.Columns),
                fov_r=int(ds.Rows) * float(ds.PixelSpacing[0]), fov_c=int(ds.Columns) * float(ds.PixelSpacing[1]))

fov = pd.DataFrame(Parallel(n_jobs=-1, batch_size=64)(
    delayed(fov_of)(s, r) for s, r in zip(series.StudyInstanceUID, series.SeriesInstanceUID)))
fov = fov.merge(series, on=["StudyInstanceUID", "SeriesInstanceUID"])
fov["fov_max"] = fov[["fov_r", "fov_c"]].max(axis=1)
fov.to_csv(f"{OUT}/series_fov.csv", index=False)
print(fov.fov_max.describe(percentiles=[.05, .25, .5, .75, .95, .99]).round(1))
print(fov.groupby("Anatomical_Plane").fov_max.median().round(1))
tab = pd.DataFrame({f"px={px}": {size: round(float((fov.fov_max <= size * px).mean()), 3) for size in (384, 448, 512, 576, 640)}
                    for px in (0.3125, 0.375, 0.4375)})
tab.index.name = "out_size"
print("fraction of series fully inside the output window (no crop):")
print(tab)
