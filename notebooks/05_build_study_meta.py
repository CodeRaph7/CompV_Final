# %% [markdown]
# # 05 — Build series_headers.csv and study_meta.csv (replaces the lost outputs of notebook 02)
# Needs only the competition attached (+ Internet ON once if `langdetect` must be installed).
# Reads ONE header per series (first file), builds study-level scanner fingerprints, report language,
# and prints the tables needed to define pseudo-sites (language x vendor x fingerprint).
# Outputs in /kaggle/working: series_headers.csv, study_meta.csv, phase5_results.json

# %%
import os, json, warnings, subprocess, sys
import numpy as np
import pandas as pd
import pydicom
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
COMP = "/kaggle/input/competitions/rsna-knee-abnormality-detection"
IMG = f"{COMP}/train_series"
OUT = "/kaggle/working"
SEED = 42
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
TAGS = ["Manufacturer", "ManufacturerModelName", "SoftwareVersions", "MagneticFieldStrength", "DeviceSerialNumber",
        "ImagingFrequency", "ReceiveCoilName", "TransmitCoilName", "RepetitionTime", "EchoTime", "EchoTrainLength",
        "FlipAngle", "SliceThickness", "SpacingBetweenSlices", "BodyPartExamined", "Laterality",
        "Rows", "Columns", "BitsStored"]
RESULTS = {}

# %% [markdown]
# ## Functions

# %%
def read_tags(study, ser):
    d = f"{IMG}/{study}/{ser}"
    files = sorted(os.listdir(d))
    ds = pydicom.dcmread(f"{d}/{files[0]}", stop_before_pixels=True)
    out = dict(StudyInstanceUID=study, SeriesInstanceUID=ser, n_files=len(files))
    for t in TAGS:
        v = getattr(ds, t, None)
        v = None if v is None else str(v).strip()
        out[t] = v if v else None
    ps = getattr(ds, "PixelSpacing", None)
    out["px"] = float(ps[0]) if ps else None
    return out


def vendor(s):
    u = str(s).upper() if s is not None and s == s else ""
    for key, name in [("SIEMENS", "Siemens"), ("PHILIPS", "Philips"), ("GEHC", "GE"), ("GE ", "GE"), ("GE_", "GE"), ("TOSHIBA", "Canon/Toshiba"),
                      ("CANON", "Canon/Toshiba"), ("HITACHI", "Hitachi"), ("FUJI", "Fujifilm"), ("UNITED", "United Imaging"),
                      ("UIH", "United Imaging"), ("ESAOTE", "Esaote")]:
        if key in u + " ":
            return name
    return "other/missing" if not u else u.title()


def mode(s):
    s = s.dropna()
    return s.value_counts().index[0] if len(s) else None


def aggregate_studies(hdr, train, langs):
    """One row per study: fingerprint (mode over its series), coverage of default series, language, labels."""
    h = hdr.copy()
    h["vendor"] = h.Manufacturer.map(vendor)
    field = pd.to_numeric(h.MagneticFieldStrength, errors="coerce").round(2)
    h["fingerprint"] = (h.vendor + "|" + h.ManufacturerModelName.fillna("?") + "|" +
                        h.SoftwareVersions.fillna("?") + "|" + field.astype(str))
    g = h.groupby("StudyInstanceUID")
    sm = pd.DataFrame({
        "n_series": g.size(),
        "vendor": g.vendor.agg(mode),
        "model": g.ManufacturerModelName.agg(mode),
        "field_T": g.MagneticFieldStrength.agg(mode),
        "fingerprint": g.fingerprint.agg(mode),
        "n_fingerprints": g.fingerprint.nunique(),
        "device_serial": g.DeviceSerialNumber.agg(mode),
        "n_serials": g.DeviceSerialNumber.nunique(),
        "receive_coil": g.ReceiveCoilName.agg(mode),
        "px_median": g.px.median(),
        "has_S1": g.apply(lambda x: bool(((x.Anatomical_Plane == "Sagittal") & (x.Fluid_Sensitive == 1)).any())),
        "has_C1": g.apply(lambda x: bool(((x.Anatomical_Plane == "Coronal") & (x.Fluid_Sensitive == 1)).any())),
        "has_A1": g.apply(lambda x: bool(((x.Anatomical_Plane == "Axial") & (x.Fluid_Sensitive == 1)).any())),
    }).reset_index()
    t = train[["StudyInstanceUID", "Report"] + LABELS].copy()
    t["n_words"] = t.Report.fillna("").str.split().str.len()
    t["n_expert_labels"] = t[LABELS].notna().sum(axis=1)
    sm = sm.merge(langs, on="StudyInstanceUID", how="left").merge(
        t[["StudyInstanceUID", "n_words", "n_expert_labels"]], on="StudyInstanceUID", how="left")
    return sm

# %% [markdown]
# ## 1. Read one header per series (a few minutes)

# %%
series = pd.read_csv(f"{COMP}/train_series.csv")
train = pd.read_csv(f"{COMP}/train.csv")
hdr = pd.DataFrame(Parallel(n_jobs=-1, batch_size=64)(
    delayed(read_tags)(s, r) for s, r in zip(series.StudyInstanceUID, series.SeriesInstanceUID)))
hdr = hdr.merge(series, on=["StudyInstanceUID", "SeriesInstanceUID"])
hdr.to_csv(f"{OUT}/series_headers.csv", index=False)
print(hdr.shape)
miss = (hdr[TAGS + ["px"]].isna().mean() * 100).round(1)
RESULTS["pct_missing_per_tag"] = miss.to_dict()
print("% missing per tag:\n", miss.to_string())

# %% [markdown]
# ## 2. Report language (same method as Phase 2: langdetect, seed 0)

# %%
try:
    import langdetect
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "langdetect"], check=True)
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

def safe_detect(t):
    try:
        return detect(t)
    except Exception:
        return None

langs = train[["StudyInstanceUID"]].copy()
langs["language"] = train.Report.fillna("").map(safe_detect)
print(langs.language.value_counts(dropna=False).to_string())

# %% [markdown]
# ## 3. Study table

# %%
sm = aggregate_studies(hdr, train, langs)
sm.to_csv(f"{OUT}/study_meta.csv", index=False)
print(sm.shape, "| columns:", list(sm.columns))
print(sm.head(3).T.to_string())

# %% [markdown]
# ## 4. What can define a site? (numbers to paste back)

# %%
n = len(sm)
RESULTS["n_studies"] = n
print("studies with >1 fingerprint:", int((sm.n_fingerprints > 1).sum()), "| with >1 device serial:", int((sm.n_serials > 1).sum()))
RESULTS["vendor_studies"] = sm.vendor.value_counts(dropna=False).to_dict()
print("\nvendor (studies):\n", sm.vendor.value_counts(dropna=False).to_string())
fp = sm.fingerprint.value_counts()
RESULTS["n_fingerprints"] = int(len(fp)); RESULTS["fp_ge50"] = int((fp >= 50).sum()); RESULTS["fp_ge100"] = int((fp >= 100).sum())
print("\nfingerprints:", len(fp), "| >=50 studies:", int((fp >= 50).sum()), "| >=100:", int((fp >= 100).sum()))
print(fp.head(25).to_string())

ser_present = sm.device_serial.notna().mean() * 100
print(f"\nDeviceSerialNumber present in {ser_present:.1f}% of studies; distinct values: {sm.device_serial.nunique()}")
RESULTS["device_serial_pct_present"] = round(float(ser_present), 1); RESULTS["device_serial_distinct"] = int(sm.device_serial.nunique())
if sm.device_serial.nunique() > 1:
    ds_counts = sm.device_serial.value_counts()
    print("studies per serial (top 15):\n", ds_counts.head(15).to_string())
    print("serials with >=30 studies:", int((ds_counts >= 30).sum()), "covering", int(ds_counts[ds_counts >= 30].sum()), "studies")
print("\nReceiveCoilName distinct:", sm.receive_coil.nunique(), "| present %:", round(sm.receive_coil.notna().mean() * 100, 1))

print("\nlanguage x vendor (studies):")
ct = pd.crosstab(sm.language.fillna("?"), sm.vendor.fillna("?"))
print(ct.to_string())
RESULTS["language_x_vendor"] = ct.to_dict()
print("\nstudies with all three default series (S1+C1+A1):", int((sm.has_S1 & sm.has_C1 & sm.has_A1).sum()), "of", n)
print("expert-labelled studies by vendor:\n", sm[sm.n_expert_labels > 0].vendor.value_counts().to_string())

# %%
json.dump(RESULTS, open(f"{OUT}/phase5_results.json", "w"), indent=1, default=str)
print("saved phase5_results.json")
