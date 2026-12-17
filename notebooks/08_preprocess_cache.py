# %% [markdown]
# # 08 — Preprocessed image cache (Phase 8)
# Saves, for every study, the central 16 slices of its Sagittal / Coronal / Axial fluid-sensitive series
# (S1 / C1 / A1) as uint8 at 384 x 384, in two variants:
# - `std`   : resample + intensity standardisation
# - `n4std` : resample + N4 bias-field correction + standardisation
# CLAHE is not stored (applied on the fly in training).
#
# Settings: CPU session (no GPU needed), competition attached. Internet ON only if SimpleITK is missing.
#
# The whole dataset does not fit into one session (12 h) or into /kaggle/working (~20 GB), so the
# studies are split into `N_SHARDS` shards. Make one copy of this notebook per shard
# (08a, 08b, ...), set `SHARD` in each, and Save & Run All each one. Each copy's output is then attachable
# as an input for the training notebooks.
#
# First run: set `RUN_FULL = False` → only the timing / size test runs (about 5 min) and prints how many
# shards are needed.

# %%
import os, time, json, random, warnings, subprocess, sys, shutil
import numpy as np
import pandas as pd
import pydicom
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu
from joblib import Parallel, delayed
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

RUN_FULL = True      # False = timing/size test only
N_SHARDS = 2         # change only if the test cell says so (then use the same value in every copy)
SHARD = 0            # 0 .. N_SHARDS-1, one value per notebook copy
N_JOBS = os.cpu_count()

# Frozen Phase-4 pipeline, with the same 192 mm window stored at 384 px (0.5 mm) instead of 512 px (0.375 mm).
CFG = dict(
    target_px=0.5, out_size=384,
    n4_shrink=8, n4_iters=[30, 20, 10],
    lo_pct=1.0, hi_pct=99.5,
    n_slices=16,
)
PLANES = {"Sagittal": "S", "Coronal": "C", "Axial": "A"}
VARIANTS = ["std", "n4std"]
for v in VARIANTS:
    os.makedirs(f"{OUT}/{v}", exist_ok=True)
print("CPUs:", N_JOBS, "| shard", SHARD, "of", N_SHARDS, "| RUN_FULL", RUN_FULL)

# %% [markdown]
# ## Pipeline functions (copied from notebook 04; the only change is that `load_series` also returns
# the orientation, laterality and the number of slices, and that N4 + standardisation run on the
# 16-slice slab instead of the whole series)

# %%
def load_series(study, ser):
    d = f"{IMG}/{study}/{ser}"
    dss = [pydicom.dcmread(f"{d}/{f}") for f in os.listdir(d)]
    iop = np.array(dss[0].ImageOrientationPatient, float)
    normal = np.cross(iop[:3], iop[3:])
    ax = int(np.argmax(np.abs(normal)))
    ipp = np.array([[float(v) for v in ds.ImagePositionPatient] for ds in dss])
    order = np.argsort(ipp[:, ax], kind="stable")            # fixed patient axis, never InstanceNumber
    vol = np.stack([
        dss[i].pixel_array.astype(np.float32) * float(getattr(dss[i], "RescaleSlope", 1) or 1)
        + float(getattr(dss[i], "RescaleIntercept", 0) or 0)
        for i in order])
    proj = ipp[order] @ normal
    gap = float(np.median(np.abs(np.diff(proj)))) if len(proj) > 1 else np.nan
    ds0 = dss[order[0]]
    meta = dict(axis=ax, px_row=float(ds0.PixelSpacing[0]), px_col=float(ds0.PixelSpacing[1]),
                slice_gap=gap, n_slices_orig=int(vol.shape[0]), rows=int(vol.shape[1]), cols=int(vol.shape[2]),
                iop=" ".join(f"{x:.3f}" for x in iop),
                laterality=str(getattr(ds0, "Laterality", "") or getattr(ds0, "ImageLaterality", "") or ""),
                manufacturer=str(getattr(ds0, "Manufacturer", "?")))
    return vol, meta


def fit_center(vol, size, fill):
    S, H, W = vol.shape
    out = np.full((S, size, size), fill, vol.dtype)
    ys, xs = max(0, (H - size) // 2), max(0, (W - size) // 2)
    yd, xd = max(0, (size - H) // 2), max(0, (size - W) // 2)
    h, w = min(H, size), min(W, size)
    out[:, yd:yd + h, xd:xd + w] = vol[:, ys:ys + h, xs:xs + w]
    return out


def resample_inplane(vol, meta, cfg):
    fov = (vol.shape[1] * meta["px_row"], vol.shape[2] * meta["px_col"])
    px_t = max(cfg["target_px"], max(fov) / cfg["out_size"])
    zr, zc = meta["px_row"] / px_t, meta["px_col"] / px_t
    v = vol
    if zr < 1 or zc < 1:
        v = ndi.gaussian_filter(v, (0, 0.5 / min(zr, 1.0), 0.5 / min(zc, 1.0)))
    v = ndi.zoom(v, (1, zr, zc), order=1)
    fill = float(np.median(np.concatenate([v[:, :8, :8].ravel(), v[:, :8, -8:].ravel(),
                                           v[:, -8:, :8].ravel(), v[:, -8:, -8:].ravel()])))
    info = dict(fov_r_mm=round(fov[0], 1), fov_c_mm=round(fov[1], 1), px_eff=px_t,
                rescaled_to_fit=bool(px_t > cfg["target_px"] + 1e-9),
                padded=bool(min(fov) < cfg["out_size"] * px_t - 1e-6))
    return fit_center(v, cfg["out_size"], fill), info


def n4_correct(vol, meta, cfg):
    try:
        v = vol - vol.min() + 1.0
        img = sitk.GetImageFromArray(v)
        px = meta.get("px_eff", cfg["target_px"])
        img.SetSpacing((px, px, max(meta["slice_gap"] if np.isfinite(meta["slice_gap"]) else 1.0, 0.1)))
        mask = sitk.OtsuThreshold(img, 0, 1, 200)
        s = cfg["n4_shrink"]
        small, small_mask = sitk.Shrink(img, [s, s, 1]), sitk.Shrink(mask, [s, s, 1])
        corr = sitk.N4BiasFieldCorrectionImageFilter()
        corr.SetMaximumNumberOfIterations(cfg["n4_iters"])
        corr.Execute(small, small_mask)
        log_bias_small = corr.GetLogBiasFieldAsImage(small)
        log_bias = sitk.Resample(log_bias_small, img, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        out = sitk.GetArrayFromImage(img / sitk.Exp(log_bias)).astype(np.float32)
        return out, float(np.std(sitk.GetArrayFromImage(log_bias))), ""
    except Exception as e:
        return vol, float("nan"), f"N4 {type(e).__name__}: {e}"


def foreground(vol):
    t = threshold_multiotsu(vol.ravel()[::7], classes=3)[0]
    return vol > t


def standardise(vol, cfg):
    body = foreground(vol)
    lo = np.percentile(vol, cfg["lo_pct"])
    hi = np.percentile(vol[body], cfg["hi_pct"])
    return np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)


def central_slab(vol, n):
    """Central n slices. Series with fewer slices are zero-padded at the end; n_valid records how many are real."""
    S = vol.shape[0]
    if S >= n:
        a = (S - n) // 2
        return vol[a:a + n], n, a
    return vol, S, 0


def to_uint8(v, n):
    out = np.zeros((n,) + v.shape[1:], np.uint8)
    out[:len(v)] = np.round(v * 255).astype(np.uint8)
    return out


def process_volume(vol, meta, cfg):
    """vol (slices, rows, cols) float32 → {variant: uint8 (n, size, size)}, info."""
    info = {}
    t0 = time.time()
    v, rinfo = resample_inplane(vol, meta, cfg); info.update(rinfo)
    slab, n_valid, first = central_slab(v, cfg["n_slices"])
    info.update(n_valid=n_valid, first_slice=first)
    m = dict(meta, px_eff=rinfo["px_eff"])
    out = {"std": to_uint8(standardise(slab, cfg), cfg["n_slices"])}
    corrected, info["n4_logbias_std"], info["n4_error"] = n4_correct(slab, m, cfg)
    out["n4std"] = to_uint8(standardise(corrected, cfg), cfg["n_slices"])
    info["proc_s"] = round(time.time() - t0, 2)
    return out, info

# %% [markdown]
# ## Self-test on a synthetic volume (no data needed)

# %%
rng = np.random.default_rng(0)
yy, xx = np.mgrid[:256, :256]
blob = (((yy - 128) ** 2 + (xx - 128) ** 2) < 80 ** 2).astype(np.float32)
field = 1 + 0.6 * (xx / 256.0)
for n_sl in (24, 10):                                       # longer and shorter than 16 slices
    fake = np.stack([100 * blob * field + rng.normal(0, 3, blob.shape) for _ in range(n_sl)]).astype(np.float32)
    o, inf = process_volume(fake, dict(px_row=0.6, px_col=0.6, slice_gap=3.5), CFG)
    c = CFG["out_size"] // 2
    r = {k: round(float(o[k][0, c, c + 40:c + 60].mean() / o[k][0, c, c - 60:c - 40].mean()), 2) for k in o}
    print(n_sl, "slices ->", {k: (o[k].shape, o[k].dtype) for k in o}, "| n_valid", inf["n_valid"],
          "| right/left ratio", r, "| empty slices", int((o["std"].reshape(16, -1).max(1) == 0).sum()))

# %% [markdown]
# ## Series list: one S1 / C1 / A1 per study (if a study has several, the one with the most slices)

# %%
series = pd.read_csv(f"{COMP}/train_series.csv")
fs1 = series[(series.Fluid_Sensitive == 1) & series.Anatomical_Plane.isin(PLANES)].copy()
fs1["n_files"] = [len(os.listdir(f"{IMG}/{s}/{r}")) for s, r in zip(fs1.StudyInstanceUID, fs1.SeriesInstanceUID)]
print("FS1 series:", len(fs1), "| studies with >1 FS1 series in a plane:",
      int((fs1.groupby(["StudyInstanceUID", "Anatomical_Plane"]).size() > 1).sum()))
sel = (fs1.sort_values(["StudyInstanceUID", "Anatomical_Plane", "n_files", "SeriesInstanceUID"],
                       ascending=[True, True, False, True])
          .drop_duplicates(["StudyInstanceUID", "Anatomical_Plane"]))
studies = np.array(sorted(series.StudyInstanceUID.unique()))
shard_of = {s: i % N_SHARDS for i, s in enumerate(studies)}
sel["shard"] = sel.StudyInstanceUID.map(shard_of)
print("selected series:", len(sel), "| per plane:", sel.Anatomical_Plane.value_counts().to_dict())
print("studies:", len(studies), "| series per shard:", sel.shard.value_counts().sort_index().to_dict())
print("slices per selected series: <16:", int((sel.n_files < 16).sum()), "| median", int(sel.n_files.median()))

# %% [markdown]
# ## Worker: one study → one .npz per variant (keys S, C, A for the planes present)

# %%
def process_study(study, rows, cfg=CFG):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)      # one thread per worker, joblib does the parallelism
    arrays = {v: {} for v in VARIANTS}
    recs = []
    for _, r in rows.iterrows():
        rec = dict(StudyInstanceUID=study, SeriesInstanceUID=r.SeriesInstanceUID, plane=r.Anatomical_Plane, error="")
        try:
            t0 = time.time()
            vol, meta = load_series(study, r.SeriesInstanceUID)
            rec["load_s"] = round(time.time() - t0, 2)
            out, info = process_volume(vol, meta, cfg)
            rec.update(meta); rec.update(info)
            for v in VARIANTS:
                arrays[v][PLANES[r.Anatomical_Plane]] = out[v]
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        recs.append(rec)
    for v in VARIANTS:
        if arrays[v]:
            np.savez_compressed(f"{OUT}/{v}/{study}.npz", **arrays[v])
    return recs


def run(study_list):
    groups = dict(tuple(sel[sel.StudyInstanceUID.isin(study_list)].groupby("StudyInstanceUID")))
    res = Parallel(n_jobs=N_JOBS, batch_size=1, verbose=0)(
        delayed(process_study)(s, groups[s]) for s in study_list if s in groups)
    return pd.DataFrame([r for rs in res for r in rs])

# %% [markdown]
# ## Timing and size test (20 studies from this shard), projection for the full run

# %%
my_studies = [s for s in studies if shard_of[s] == SHARD]
test_studies = list(np.random.default_rng(SEED).choice(my_studies, 20, replace=False))
t0 = time.time()
test_idx = run(test_studies)
wall = time.time() - t0
size_mb = {v: sum(os.path.getsize(f"{OUT}/{v}/{s}.npz") for s in test_studies
                  if os.path.exists(f"{OUT}/{v}/{s}.npz")) / 1e6 for v in VARIANTS}
n_ser_total = len(sel)
sec_per_series_wall = wall / len(test_idx)
print(f"{len(test_idx)} series in {wall:.0f} s wall with {N_JOBS} workers -> {sec_per_series_wall:.2f} s/series")
print("per-series means (s):", test_idx[["load_s", "proc_s"]].mean().round(2).to_dict(),
      "| errors:", int((test_idx.error != "").sum()))
print("MB per study:", {v: round(size_mb[v] / len(test_studies), 2) for v in VARIANTS})
proj_h = sec_per_series_wall * n_ser_total / 3600
proj_gb = sum(size_mb.values()) / len(test_studies) * len(studies) / 1e3
print(f"projection, all {len(studies)} studies: {proj_h:.1f} h compute, {proj_gb:.1f} GB on disk (both variants)")
need = int(np.ceil(max(proj_h / 10.0, proj_gb / 17.0)))      # keep each shard < 10 h and < 17 GB
print(f"shards needed: {need} (current N_SHARDS = {N_SHARDS})")
print(test_idx[["plane", "manufacturer", "n_slices_orig", "n_valid", "px_eff", "rescaled_to_fit",
                "padded", "n4_logbias_std", "load_s", "proc_s", "error"]].head(12).to_string())

# %%
# Visual check: middle slice of each plane, both variants, for 3 test studies
show = test_studies[:3]
fig, axes = plt.subplots(len(show), 6, figsize=(18, 3 * len(show)))
for i, s in enumerate(show):
    for j, (v, p) in enumerate([(v, p) for p in "SCA" for v in VARIANTS]):
        f = f"{OUT}/{v}/{s}.npz"
        ax = axes[i, j]; ax.axis("off")
        if os.path.exists(f):
            z = np.load(f)
            if p in z:
                ax.imshow(z[p][8], cmap="gray", vmin=0, vmax=255)
        if i == 0:
            ax.set_title(f"{p} {v}")
plt.tight_layout(); plt.savefig(f"{OUT}/cache_check.png", dpi=60); plt.show()

# %% [markdown]
# ## Full run for this shard (checkpointed index; files already written are skipped)

# %%
if RUN_FULL:
    done = set(test_studies)
    idx_parts = [test_idx]
    todo = [s for s in my_studies if s not in done]
    CH = 200
    t_start = time.time()
    for k in range(0, len(todo), CH):
        part = todo[k:k + CH]
        t0 = time.time()
        idx_parts.append(run(part))
        pd.concat(idx_parts).to_csv(f"{OUT}/cache_index_shard{SHARD}.csv", index=False)
        used = shutil.disk_usage(OUT).used / 1e9
        print(f"{min(k + CH, len(todo))}/{len(todo)}  chunk {time.time() - t0:.0f} s  "
              f"elapsed {(time.time() - t_start) / 3600:.2f} h  working-dir {used:.1f} GB used")
    idx = pd.concat(idx_parts, ignore_index=True)
else:
    idx = test_idx
idx.to_csv(f"{OUT}/cache_index_shard{SHARD}.csv", index=False)

# %% [markdown]
# ## Summary for the log

# %%
summary = dict(
    shard=SHARD, n_shards=N_SHARDS, cfg=CFG, run_full=RUN_FULL,
    studies=int(idx.StudyInstanceUID.nunique()), series=len(idx),
    errors=int((idx.error != "").sum()),
    n4_errors=int((idx.get("n4_error", pd.Series(dtype=str)).fillna("") != "").sum()),
    series_lt16_slices=int((idx.n_valid < CFG["n_slices"]).sum()),
    rescaled_to_fit=int(idx.rescaled_to_fit.fillna(False).sum()), padded=int(idx.padded.fillna(False).sum()),
    laterality=idx.laterality.fillna("").replace("", "<empty>").value_counts().to_dict(),
    mean_load_s=round(float(idx.load_s.mean()), 2), mean_proc_s=round(float(idx.proc_s.mean()), 2),
    files={v: len(os.listdir(f"{OUT}/{v}")) for v in VARIANTS},
    gb={v: round(sum(os.path.getsize(f"{OUT}/{v}/{f}") for f in os.listdir(f"{OUT}/{v}")) / 1e9, 2) for v in VARIANTS},
)
print(json.dumps(summary, indent=1, default=str))
print("\nper plane:\n", idx.groupby("plane").agg(series=("SeriesInstanceUID", "size"),
                                                lt16=("n_valid", lambda x: int((x < 16).sum())),
                                                fit=("rescaled_to_fit", "sum"), pad=("padded", "sum")).to_string())
if summary["errors"]:
    print("\nerrors (first 5):\n", idx.loc[idx.error != "", ["plane", "error"]].head().to_string())
json.dump(summary, open(f"{OUT}/phase8_shard{SHARD}.json", "w"), indent=1, default=str)
