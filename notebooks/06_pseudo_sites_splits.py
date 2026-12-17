# %% [markdown]
# # 06 — Pseudo-sites and study-level splits
# Inputs: competition + the saved output of notebook 05 (`study_meta.csv`).
#
# - site_coarse = report language (country / institution group). Unit held out for the external test.
# - site_fine   = language | vendor. Used to stratify splits and to break results down
#   (separates the mixed English sources).
# - External test = whole held-out languages (HELDOUT). Remaining studies: train / val / internal test,
#   stratified by site_fine. The 58 expert-labelled studies never enter training (evaluation only).
# Output: splits.csv + summary tables (phase6_results.json).

# %%
import os, json
import numpy as np
import pandas as pd

COMP = "/kaggle/input/competitions/rsna-knee-abnormality-detection"
OUT = "/kaggle/working"
SEED = 42
HELDOUT = ["tr", "bg"]           # external-test languages (change here if needed)
FRACS = (0.70, 0.15, 0.15)       # train / val / internal test, within the remaining languages
MIN_STRATUM = 10                 # site_fine groups smaller than this are pooled for stratification
RESULTS = dict(heldout=HELDOUT, fracs=FRACS, seed=SEED)

def find_input(name):
    for root, dirs, files in os.walk("/kaggle/input"):
        if "competitions" in dirs:
            dirs.remove("competitions")
        if name in files:
            print(name, "->", os.path.join(root, name))
            return os.path.join(root, name)
    raise FileNotFoundError(f"{name} not found: attach the saved output of notebook 05")

# %% [markdown]
# ## Functions

# %%
def add_sites(sm):
    sm = sm.copy()
    sm["vendor"] = sm.vendor.replace({"Gehc": "GE"})                       # GEHC spelling (fixed in 05 too)
    sm["vendor"] = sm.vendor.where(sm.vendor.isin(["Siemens", "Philips", "GE", "Canon/Toshiba"]), "other")
    sm["site_coarse"] = sm.language.fillna("unknown")
    sm["site_fine"] = sm.site_coarse + "|" + sm.vendor
    return sm


def make_splits(sm, heldout, fracs, seed, min_stratum):
    sm = sm.copy()
    sm["is_expert"] = sm.n_expert_labels > 0
    sm["split"] = None
    sm.loc[sm.site_coarse.isin(heldout), "split"] = "external_test"
    pool = sm[sm.split.isna() & ~sm.is_expert]
    counts = pool.site_fine.value_counts()
    strata = pool.site_fine.where(pool.site_fine.map(counts) >= min_stratum, "pooled_rare")
    rng = np.random.default_rng(seed)
    for _, idx in pool.groupby(strata).groups.items():
        idx = np.array(idx); rng.shuffle(idx)
        n = len(idx); n_tr = int(round(n * fracs[0])); n_va = int(round(n * fracs[1]))
        sm.loc[idx[:n_tr], "split"] = "train"
        sm.loc[idx[n_tr:n_tr + n_va], "split"] = "val"
        sm.loc[idx[n_tr + n_va:], "split"] = "internal_test"
    sm.loc[sm.split.isna() & sm.is_expert, "split"] = "expert_eval_internal"   # expert studies of non-held-out languages
    sm["expert_external"] = sm.is_expert & sm.site_coarse.isin(heldout)        # expert studies inside held-out languages
    return sm

# %% [markdown]
# ## 1. Load and diagnose: does a scanner fingerprint appear in several languages?

# %%
sm = add_sites(pd.read_csv(find_input("study_meta.csv")))
print(sm.shape)
top = sm.fingerprint.value_counts().head(25).index
ct = pd.crosstab(sm[sm.fingerprint.isin(top)].fingerprint, sm.site_coarse)
print(ct.to_string())
n_lang = (ct > 0).sum(axis=1)
print("\nlanguages per top-25 fingerprint:", n_lang.value_counts().sort_index().to_dict())
RESULTS["languages_per_top25_fingerprint"] = n_lang.value_counts().sort_index().to_dict()
print("\nsite_fine sizes:\n", sm.site_fine.value_counts().to_string())

# %% [markdown]
# ## 2. Splits

# %%
sp = make_splits(sm, HELDOUT, FRACS, SEED, MIN_STRATUM)
sp[["StudyInstanceUID", "site_coarse", "site_fine", "vendor", "fingerprint", "split", "is_expert",
    "expert_external", "has_S1", "has_C1", "has_A1"]].to_csv(f"{OUT}/splits.csv", index=False)

summ = sp.groupby("split").agg(studies=("StudyInstanceUID", "size"), expert=("is_expert", "sum"),
                               all3=("has_S1", lambda s: int((s & sp.loc[s.index, "has_C1"] & sp.loc[s.index, "has_A1"]).sum())))
summ["pct"] = (summ.studies / len(sp) * 100).round(1)
print(summ.to_string())
print("\nvendor mix per split (% of studies):\n", (pd.crosstab(sp.split, sp.vendor, normalize="index") * 100).round(1).to_string())
print("\nlanguage per split:\n", pd.crosstab(sp.site_coarse, sp.split).to_string())

seen = set(sp[sp.split == "train"].fingerprint.dropna())
ext = sp[sp.split == "external_test"]
frac_seen = float(ext.fingerprint.isin(seen).mean())
print(f"\nexternal-test studies whose scanner fingerprint also occurs in train: {frac_seen:.1%}")
print("expert-labelled studies: internal eval", int((sp.split == "expert_eval_internal").sum()),
      "| inside held-out languages", int(sp.expert_external.sum()))
RESULTS.update(split_summary=summ.to_dict(), external_fingerprint_seen_in_train=round(frac_seen, 3),
               expert_internal=int((sp.split == "expert_eval_internal").sum()), expert_external=int(sp.expert_external.sum()))
json.dump(RESULTS, open(f"{OUT}/phase6_results.json", "w"), indent=1, default=str)
print("saved splits.csv, phase6_results.json")
