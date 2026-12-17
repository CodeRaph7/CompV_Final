# %% [markdown]
# # 03 — Phase 3 checks (open questions from Phase 2)
# Run on Kaggle with the competition attached and the output of notebook 02
# (`train_series_headers.csv`, `study_meta.csv`) added as an input.
#
# Answers:
# 1. Multi-frame files (NumberOfFrames > 1)?
# 2. Slice ordering: IPP projected on the slice normal vs InstanceNumber; spacing consistency.
# 3. RescaleSlope / RescaleIntercept != (1, 0)?
# 4. Visual check of series whose BodyPartExamined is not KNEE.
# 5. Report-language spot check (one report per language).
#
# Every result is printed AND written to `phase3_results.json` so it can be copied into the research log.

# %%
import os, glob, json, random, warnings
from collections import Counter
import numpy as np
import pandas as pd
import pydicom
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
COMP = "/kaggle/input/competitions/rsna-knee-abnormality-detection"
OUT = "/kaggle/working"
SEED = 42
N_SAMPLE_SERIES = 400      # series read file-by-file for Q2/Q3 (all files of each series)
random.seed(SEED); np.random.seed(SEED)
RESULTS = {}

def find_input(name):
    for root, dirs, files in os.walk("/kaggle/input"):
        if "competitions" in dirs:
            dirs.remove("competitions")   # skip the 819k DICOM files
        if name in files:
            path = os.path.join(root, name)
            print(name, "->", path)
            return path
    print(f"{name} not found (notebook 02 output not attached / not saved) -> fallback used")
    return None

# what notebook-02 output actually contains (diagnostic)
for root, dirs, files in os.walk("/kaggle/input/notebooks"):
    print(root, files[:20])

series = pd.read_csv(f"{COMP}/train_series.csv")
train = pd.read_csv(f"{COMP}/train.csv")
p = find_input("study_meta.csv")
smeta = pd.read_csv(p) if p else None   # optional: only used for report languages (cell 5)
print(series.shape, train.shape, None if smeta is None else smeta.shape)

# %% [markdown]
# ## 0. Locate series directories

# %%
print(sorted(os.listdir(COMP)))
img_root = f"{COMP}/train_series"
print(os.listdir(img_root)[:3])
s0 = os.listdir(img_root)[0]
print(os.listdir(f"{img_root}/{s0}")[:3])

def series_dir(study, ser):
    d = f"{img_root}/{study}/{ser}"
    if os.path.isdir(d):
        return d
    hits = glob.glob(f"{img_root}/**/{ser}", recursive=True)
    return hits[0] if hits else None

r0 = series.iloc[0]
d0 = series_dir(r0.StudyInstanceUID, r0.SeriesInstanceUID)
print("example series dir:", d0, "| files:", len(os.listdir(d0)), os.listdir(d0)[:3])

# %% [markdown]
# ## 1 + 3. Multi-frame and rescale — first file of EVERY series (header only)

# %%
TAGS = ["NumberOfFrames", "RescaleSlope", "RescaleIntercept", "SOPClassUID", "BitsStored", "Rows", "Columns",
        "BodyPartExamined", "Manufacturer"]

def first_file_tags(study, ser):
    d = series_dir(study, ser)
    files = sorted(os.listdir(d))
    ds = pydicom.dcmread(f"{d}/{files[0]}", stop_before_pixels=True)
    out = {"StudyInstanceUID": study, "SeriesInstanceUID": ser, "n_files": len(files)}
    for t in TAGS:
        v = getattr(ds, t, None)
        out[t] = str(v) if v is not None else None
    return out

ff = Parallel(n_jobs=-1, batch_size=64)(
    delayed(first_file_tags)(s, r) for s, r in zip(series.StudyInstanceUID, series.SeriesInstanceUID))
ff = pd.DataFrame(ff)
ff.to_csv(f"{OUT}/series_firstfile_tags.csv", index=False)

nf = pd.to_numeric(ff.NumberOfFrames, errors="coerce")
slope = pd.to_numeric(ff.RescaleSlope, errors="coerce")
icpt = pd.to_numeric(ff.RescaleIntercept, errors="coerce")
RESULTS["Q1_multiframe"] = {
    "NumberOfFrames_present": int(nf.notna().sum()),
    "NumberOfFrames_value_counts": nf.value_counts(dropna=False).head(10).to_dict(),
    "series_with_frames_gt1": int((nf > 1).sum()),
    "SOPClassUID_counts": ff.SOPClassUID.value_counts(dropna=False).to_dict(),
}
RESULTS["Q3_rescale_firstfile"] = {
    "slope_present": int(slope.notna().sum()),
    "slope_value_counts": slope.value_counts(dropna=False).head(10).to_dict(),
    "intercept_value_counts": icpt.value_counts(dropna=False).head(10).to_dict(),
    "series_slope_ne_1": int(((slope.notna()) & (slope != 1)).sum()),
    "series_intercept_ne_0": int(((icpt.notna()) & (icpt != 0)).sum()),
}
print(json.dumps(RESULTS, indent=1, default=str))

# %% [markdown]
# ## 2 + 3b. Slice ordering and within-series consistency — all files of a stratified sample

# %%
smp = (series.groupby(["Anatomical_Plane", "Fluid_Sensitive"], group_keys=False)
       .apply(lambda g: g.sample(min(len(g), N_SAMPLE_SERIES // 6), random_state=SEED)))

def series_geometry(study, ser):
    d = series_dir(study, ser)
    rows = []
    for f in sorted(os.listdir(d)):
        ds = pydicom.dcmread(f"{d}/{f}", stop_before_pixels=True)
        rows.append(dict(
            inst=int(getattr(ds, "InstanceNumber", -1) or -1),
            ipp=[float(x) for x in ds.ImagePositionPatient],
            iop=[float(x) for x in ds.ImageOrientationPatient],
            slope=float(getattr(ds, "RescaleSlope", 1) or 1),
            icpt=float(getattr(ds, "RescaleIntercept", 0) or 0),
            frames=int(getattr(ds, "NumberOfFrames", 1) or 1),
            shape=(int(ds.Rows), int(ds.Columns)),
            thick=float(getattr(ds, "SliceThickness", np.nan) or np.nan),
            sbs=float(getattr(ds, "SpacingBetweenSlices", np.nan) or np.nan),
        ))
    iop = np.array([r["iop"] for r in rows])
    normal = np.cross(iop[0, :3], iop[0, 3:])
    pos = np.array([np.dot(r["ipp"], normal) for r in rows])
    inst = np.array([r["inst"] for r in rows])
    order_pos = np.argsort(pos, kind="stable")
    order_inst = np.argsort(inst, kind="stable")
    gaps = np.diff(np.sort(pos))
    med_gap = float(np.median(gaps)) if len(gaps) else np.nan
    same_order = np.array_equal(order_pos, order_inst)
    rev_order = np.array_equal(order_pos, order_inst[::-1])
    return dict(
        StudyInstanceUID=study, SeriesInstanceUID=ser, n=len(rows),
        iop_constant=bool(np.allclose(iop, iop[0], atol=1e-3)),
        dup_positions=int(len(pos) - len(np.unique(np.round(pos, 3)))),
        inst_unique=bool(len(np.unique(inst)) == len(inst)),
        inst_order=("same" if same_order else "reversed" if rev_order else "different"),
        med_gap=med_gap,
        gap_cv=float(np.std(gaps) / med_gap) if len(gaps) and med_gap > 0 else np.nan,
        max_gap_ratio=float(gaps.max() / med_gap) if len(gaps) and med_gap > 0 else np.nan,
        thick=rows[0]["thick"], sbs=rows[0]["sbs"],
        shape_constant=len({r["shape"] for r in rows}) == 1,
        slope_values=sorted({r["slope"] for r in rows}),
        icpt_values=sorted({r["icpt"] for r in rows}),
        frames_max=max(r["frames"] for r in rows),
    )

geo = Parallel(n_jobs=-1)(delayed(series_geometry)(s, r)
                          for s, r in zip(smp.StudyInstanceUID, smp.SeriesInstanceUID))
geo = pd.DataFrame(geo).merge(series, on=["StudyInstanceUID", "SeriesInstanceUID"])
geo.to_csv(f"{OUT}/series_geometry_sample.csv", index=False)

geo["gap_vs_sbs"] = geo.med_gap / geo.sbs
geo["gap_vs_thick"] = geo.med_gap / geo.thick
RESULTS["Q2_slice_ordering"] = {
    "n_series_sampled": len(geo),
    "iop_constant_within_series": int(geo.iop_constant.sum()),
    "series_with_duplicate_positions": int((geo.dup_positions > 0).sum()),
    "instance_number_unique": int(geo.inst_unique.sum()),
    "instance_vs_position_order": geo.inst_order.value_counts().to_dict(),
    "gap_cv_median": float(geo.gap_cv.median()),
    "series_max_gap_ratio_gt_1.5": int((geo.max_gap_ratio > 1.5).sum()),
    "median_gap_over_SpacingBetweenSlices_q05_50_95": geo.gap_vs_sbs.quantile([.05, .5, .95]).round(3).tolist(),
    "median_gap_over_SliceThickness_q05_50_95": geo.gap_vs_thick.quantile([.05, .5, .95]).round(3).tolist(),
    "shape_constant_within_series": int(geo.shape_constant.sum()),
}
RESULTS["Q3_rescale_within_series"] = {
    "series_with_varying_slope": int((geo.slope_values.str.len() > 1).sum()),
    "series_with_varying_intercept": int((geo.icpt_values.str.len() > 1).sum()),
    "frames_max_over_sample": int(geo.frames_max.max()),
}
print(json.dumps({k: RESULTS[k] for k in ("Q2_slice_ordering", "Q3_rescale_within_series")}, indent=1, default=str))
print(geo[geo.inst_order != "same"][["Anatomical_Plane", "inst_order", "n"]].value_counts().head(20))

# %% [markdown]
# ## 4. Visual check — series with BodyPartExamined not KNEE

# %%
bp_col = "BodyPartExamined"   # read from DICOM in the first-file pass (ff)
bp = ff[bp_col].fillna("<missing>").str.upper().str.strip()
RESULTS["Q4_bodypart_counts"] = bp.value_counts().to_dict()
print(bp.value_counts().head(30))
nonknee = ff[~bp.str.contains("KNEE") & (bp != "<MISSING>")]
print(len(nonknee), "series with non-KNEE BodyPartExamined")

def mid_slice(study, ser):
    d = series_dir(study, ser)
    dss = [pydicom.dcmread(f"{d}/{f}") for f in sorted(os.listdir(d))]
    normal = np.cross(np.array(dss[0].ImageOrientationPatient[:3], float),
                      np.array(dss[0].ImageOrientationPatient[3:], float))
    dss.sort(key=lambda x: float(np.dot(np.array(x.ImagePositionPatient, float), normal)))
    ds = dss[len(dss) // 2]
    img = ds.pixel_array.astype(np.float32)
    if img.ndim == 3:
        img = img[img.shape[0] // 2]
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)

# one example per non-knee value (up to 24), then random fill
pick = nonknee.groupby(nonknee[bp_col].str.upper()).head(1)
if len(pick) < 24:
    pick = pd.concat([pick, nonknee.drop(pick.index).sample(min(24 - len(pick), len(nonknee) - len(pick)), random_state=SEED)])
pick = pick.head(24)
fig, axes = plt.subplots(4, 6, figsize=(18, 12))
for ax, (_, r) in zip(axes.ravel(), pick.iterrows()):
    try:
        ax.imshow(mid_slice(r.StudyInstanceUID, r.SeriesInstanceUID), cmap="gray")
        ax.set_title(str(r[bp_col])[:20], fontsize=9)
    except Exception as e:
        ax.set_title(f"ERR {type(e).__name__}", fontsize=8)
    ax.axis("off")
for ax in axes.ravel()[len(pick):]:
    ax.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/nonknee_bodypart_montage.png", dpi=80); plt.show()
# -> Look at the montage and record: are these knees? (yes / no / which ones)

# %% [markdown]
# ## 5. Report-language spot check — 2 reports per detected language

# %%
if smeta is not None and any("lang" in c.lower() for c in smeta.columns):
    lang_col = next(c for c in smeta.columns if "lang" in c.lower())
    langs = smeta[["StudyInstanceUID", lang_col]]
else:   # redetect (same method as Phase 2: langdetect)
    try:
        import langdetect
    except ImportError:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "langdetect"], check=True)
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0
    def safe_detect(t):
        try:
            return detect(t)
        except Exception:
            return None
    lang_col = "lang"
    langs = train[["StudyInstanceUID"]].copy()
    langs[lang_col] = train.Report.fillna("").map(safe_detect)
    langs.to_csv(f"{OUT}/report_language.csv", index=False)
    RESULTS["Q5_language_counts"] = langs[lang_col].value_counts(dropna=False).to_dict()
    print(langs[lang_col].value_counts(dropna=False))
spot = (langs.merge(train[["StudyInstanceUID", "Report"]])
        .groupby(lang_col, group_keys=False).apply(lambda g: g.sample(min(2, len(g)), random_state=SEED)))
for _, r in spot.iterrows():
    print(f"=== [{r[lang_col]}] {r.StudyInstanceUID}\n{r.Report[:400]}\n")
# -> Record per language: detection correct? (yes / no)

# %%
with open(f"{OUT}/phase3_results.json", "w") as f:
    json.dump(RESULTS, f, indent=1, default=str)
print("saved", f"{OUT}/phase3_results.json")
