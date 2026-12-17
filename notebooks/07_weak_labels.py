# %% [markdown]
# # 07 — Weak labels from radiology reports (local open-weight LLM, data stays on Kaggle)
# Settings: Accelerator = **GPU T4 x2**. Inputs: competition; optionally notebook 06 output (`splits.csv`)
# for the per-split summary. Model: Qwen2.5-7B-Instruct, either attached as a Kaggle Model
# (Add Input -> Models -> "Qwen2.5" -> Transformers -> 7b-instruct) or downloaded from Hugging Face (Internet ON).
#
# For each report and each of the 12 labels the model answers 1 (present), 0 (absent / normal), null (not mentioned).
# Step A: the 58 expert-labelled studies only -> agreement with expert labels + timing (decides if the full run is worth it).
# Step B: all 4,407 reports, in chunks, appended to weak_labels_raw.csv (re-running skips finished studies).
#
# Caveat: the label definitions in the prompt are OUR reading of the label names (competition definitions not checked).
# If they are changed after looking at step A, step-A agreement becomes optimistic: record any change in the log.

# %%
import os, re, json, time, glob
import numpy as np
import pandas as pd

COMP = "/kaggle/input/competitions/rsna-knee-abnormality-detection"
OUT = "/kaggle/working"
os.environ.setdefault("HF_HOME", "/tmp/hf")
HF_ID = "Qwen/Qwen2.5-7B-Instruct"
BATCH = 8                 # reports per generate() call
MAX_NEW_TOKENS = 160
CHUNK = 256               # studies per checkpoint write in step B
RUN_FULL = True           # set False to stop after step A
LABELS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA", "Lateral OA", "PF OA",
          "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]

SYSTEM = """You extract findings from knee MRI reports. Reports can be in English, Spanish, Turkish, Croatian, Greek, German, Bulgarian, Dutch or French. Read the whole report, including the conclusion/impression.
For each finding answer:
1 = the report says it is present (also partial, mild, small, suspected or probable),
0 = the report says it is absent, or that the structure is normal/intact,
null = the report does not mention it.
Findings:
- ACL: anterior cruciate ligament tear (partial or complete) or ACL graft rupture.
- MCL: medial collateral ligament injury (sprain, partial or complete tear).
- Medial Meniscus: tear of the medial meniscus. Degeneration/myxoid change without a tear = 0.
- Lateral Meniscus: tear of the lateral meniscus. Degeneration without a tear = 0.
- Medial OA: osteoarthritis of the medial femorotibial compartment (degenerative cartilage loss, osteophytes, joint-space narrowing).
- Lateral OA: osteoarthritis of the lateral femorotibial compartment.
- PF OA: osteoarthritis or degenerative chondropathy of the patellofemoral compartment.
- Effusion: joint effusion larger than physiological. "Physiological/minimal fluid" = 0.
- Synovitis: synovitis or synovial thickening/proliferation.
- Baker's: Baker's (popliteal) cyst.
- Contusion: bone contusion, bone bruise or traumatic bone marrow oedema.
- Fracture: any fracture (including osteochondral, impaction or stress fracture).
Answer with one JSON object only, with exactly these keys:
{"ACL": 0, "MCL": 0, "Medial Meniscus": 0, "Lateral Meniscus": 0, "Medial OA": 0, "Lateral OA": 0, "PF OA": 0, "Effusion": 0, "Synovitis": 0, "Baker's": 0, "Contusion": 0, "Fracture": 0}
using 1, 0 or null as values."""

# %% [markdown]
# ## Parsing and metrics (no GPU needed)

# %%
_VAL = {"1": 1.0, "true": 1.0, "0": 0.0, "false": 0.0, "null": np.nan, "none": np.nan}

def parse_output(text):
    """Per-label regex extraction (robust to extra text; the key "Baker's" contains an apostrophe)."""
    out, found = {}, 0
    for lab in LABELS:
        m = re.search(r'"' + re.escape(lab) + r'"\s*:\s*"?(1|0|null|true|false|none)"?', text, re.I)
        if m:
            out[lab] = _VAL[m.group(1).lower()]; found += 1
        else:
            out[lab] = np.nan
    out["parse_ok"] = found == len(LABELS)
    return out


def binary_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum()); tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum()); fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = tp + tn + fp + fn
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    po = (tp + tn) / n if n else np.nan
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2 if n else np.nan
    kappa = (po - pe) / (1 - pe) if n and pe != 1 else np.nan
    return dict(n=n, pos=tp + fn, tp=tp, fp=fp, fn=fn, tn=tn, acc=po, sens=sens, spec=spec, f1=f1, kappa=kappa)


def agreement_table(pred, expert):
    """pred, expert: DataFrames indexed by StudyInstanceUID with LABELS columns. 'not mentioned' -> 0."""
    rows = {}
    for lab in LABELS:
        m = expert[lab].notna()
        rows[lab] = binary_metrics(expert.loc[m, lab], pred.loc[m, lab].fillna(0))
        rows[lab]["not_mentioned"] = int(pred.loc[m, lab].isna().sum())
    t = pd.DataFrame(rows).T
    return t

# %% [markdown]
# ## Self-test of parsing/metrics (runs anywhere)

# %%
_t = parse_output('Sure: {"ACL": 1, "MCL": null, "Medial Meniscus": 0, "Lateral Meniscus": "1", "Medial OA": 0, '
                  '"Lateral OA": 0, "PF OA": true, "Effusion": 1, "Synovitis": 0, "Baker\'s": 1, "Contusion": 0, "Fracture": 0}')
assert _t["parse_ok"] and _t["ACL"] == 1 and np.isnan(_t["MCL"]) and _t["Baker's"] == 1 and _t["PF OA"] == 1
assert not parse_output('{"ACL": 1}')["parse_ok"]
_m = binary_metrics([1, 1, 0, 0], [1, 0, 0, 1]); assert _m["tp"] == 1 and _m["fn"] == 1 and abs(_m["kappa"]) < 1e-9
print("parse/metrics self-test OK")

# %% [markdown]
# ## Load model

# %%
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def find_model_dir():
    for root, dirs, files in os.walk("/kaggle/input"):
        if "competitions" in dirs:
            dirs.remove("competitions")
        if "config.json" in files and "qwen" in root.lower() and "7b" in root.lower():
            return root
    return HF_ID                      # fall back to Hugging Face download (needs Internet ON)

n_gpu = torch.cuda.device_count()
gpu_mem = sum(torch.cuda.get_device_properties(i).total_memory for i in range(n_gpu)) / 1e9
print("GPUs:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)], f"total {gpu_mem:.1f} GB")
assert n_gpu > 0, "No GPU: Settings -> Accelerator -> GPU T4 x2"
MODEL_DIR = find_model_dir(); print("model:", MODEL_DIR)

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if gpu_mem >= 28:                     # T4 x2 (2 x 15 GB): fp16 split over both GPUs
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float16, device_map="auto")
else:                                 # single 16 GB GPU: 4-bit
    from transformers import BitsAndBytesConfig
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
model.eval()
print("loaded")

# %%
def prompts_for(reports):
    return [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": f"Report:\n<<<\n{r}\n>>>"}],
                                    tokenize=False, add_generation_prompt=True) for r in reports]


@torch.no_grad()
def label_reports(df):
    """df: StudyInstanceUID, Report. Returns one row per study with raw text + parsed labels."""
    df = df.assign(_len=df.Report.fillna("").str.len()).sort_values("_len")      # similar lengths per batch
    rows = []
    for i in range(0, len(df), BATCH):
        b = df.iloc[i:i + BATCH]
        enc = tok(prompts_for(b.Report.fillna("").tolist()), return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for sid, t in zip(b.StudyInstanceUID, texts):
            rows.append(dict(StudyInstanceUID=sid, raw=t, **parse_output(t)))
    return pd.DataFrame(rows)

# %% [markdown]
# ## Step A — 58 expert-labelled studies: agreement + timing

# %%
train = pd.read_csv(f"{COMP}/train.csv")
expert = train[train[LABELS].notna().all(axis=1)].copy()
print("expert studies:", len(expert))
t0 = time.time()
pa = label_reports(expert[["StudyInstanceUID", "Report"]])
sec_per_report = (time.time() - t0) / len(expert)
pa.to_csv(f"{OUT}/weak_labels_expert58.csv", index=False)
print(f"parse_ok {pa.parse_ok.sum()}/{len(pa)} | {sec_per_report:.2f} s/report "
      f"-> estimated full run (4,407): {sec_per_report * 4407 / 3600:.1f} h")

pred = pa.set_index("StudyInstanceUID")[LABELS]
exp = expert.set_index("StudyInstanceUID")[LABELS]
agr = agreement_table(pred.loc[exp.index], exp)
print(agr[["pos", "tp", "fp", "fn", "tn", "sens", "spec", "f1", "kappa", "not_mentioned"]].round(2).to_string())
print("\nmacro: sens %.2f  spec %.2f  F1 %.2f  kappa %.2f" % tuple(agr[["sens", "spec", "f1", "kappa"]].astype(float).mean()))

# per-language accuracy (language from notebook 05/06 output if attached)
lang_file = []
for root, dirs, files in os.walk("/kaggle/input"):
    if "competitions" in dirs:
        dirs.remove("competitions")
    if "splits.csv" in files:
        lang_file = [os.path.join(root, "splits.csv")]; break
if lang_file:
    sp = pd.read_csv(lang_file[0]).set_index("StudyInstanceUID")
    acc = ((pred.loc[exp.index].fillna(0) == exp).mean(axis=1)).groupby(sp.loc[exp.index, "site_coarse"]).agg(["mean", "size"])
    print("\nper-language mean accuracy over 12 labels:\n", acc.round(3).to_string())

json.dump(dict(sec_per_report=sec_per_report, parse_ok=int(pa.parse_ok.sum()),
               agreement=agr.round(3).to_dict()), open(f"{OUT}/phase7_stepA.json", "w"), indent=1, default=str)
print("\nfailed parses (first 3):")
for t in pa[~pa.parse_ok].raw.head(3):
    print("---", t[:300])

# %% [markdown]
# ## Step B — all reports (checkpointed). Run with "Save Version -> Save & Run All" so it runs in the background.

# %%
if RUN_FULL:
    out_p = f"{OUT}/weak_labels_raw.csv"
    done = set(pd.read_csv(out_p).StudyInstanceUID) if os.path.exists(out_p) else set()
    todo = train[~train.StudyInstanceUID.isin(done)][["StudyInstanceUID", "Report"]]
    print("done", len(done), "| to do", len(todo))
    for i in range(0, len(todo), CHUNK):
        t0 = time.time()
        part = label_reports(todo.iloc[i:i + CHUNK])
        part.to_csv(out_p, mode="a", header=not os.path.exists(out_p), index=False)
        print(f"{min(i + CHUNK, len(todo))}/{len(todo)}  chunk {time.time() - t0:.0f} s  parse_ok {part.parse_ok.mean():.3f}", flush=True)

# %% [markdown]
# ## Summary: weak-label prevalence (not mentioned -> 0) overall and per split

# %%
if RUN_FULL:
    wl = pd.read_csv(f"{OUT}/weak_labels_raw.csv").drop_duplicates("StudyInstanceUID", keep="last")
    print("studies:", len(wl), "| parse_ok:", int(wl.parse_ok.sum()))
    binl = wl[LABELS].fillna(0)
    prev = pd.DataFrame({"prevalence": binl.mean().round(3), "not_mentioned": wl[LABELS].isna().mean().round(3)})
    print(prev.to_string())
    if lang_file:
        m = wl.merge(sp[["split", "site_coarse"]], left_on="StudyInstanceUID", right_index=True)
        print("\nprevalence per split:\n", m.groupby("split")[LABELS].apply(lambda d: d.fillna(0).mean()).round(3).T.to_string())
    wl.assign(**{l: binl[l].astype(int) for l in LABELS})[["StudyInstanceUID"] + LABELS + ["parse_ok"]].to_csv(
        f"{OUT}/weak_labels.csv", index=False)
    print("saved weak_labels.csv")
