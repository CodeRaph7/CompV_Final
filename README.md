# Anatomy-guided preprocessing for multi-site knee MRI abnormality detection

Computer Vision final project. Uses the Kaggle **RSNA Knee Abnormality Detection** data (not included in this repository).

**Question:** does anatomy-guided preprocessing (N4 bias correction, CLAHE, a crop around the knee joint) shrink the performance gap between hospitals seen in training and unseen hospitals?

## Main result

| Input      | Variant       | AUC internal | AUC external | Gap (95% CI)        | Train time |
| ---------- | ------------- | ------------ | ------------ | ------------------- | ---------- |
| full image | std           | 0.828        | 0.748        | 0.080 (0.058–0.104) | 48 min     |
| full image | n4std         | 0.828        | 0.752        | 0.075 (0.053–0.100) | 48 min     |
| full image | n4std + CLAHE | 0.826        | 0.743        | 0.083 (0.060–0.107) | 51 min     |
| joint crop | std           | 0.830        | 0.746        | 0.083 (0.060–0.105) | 23 min     |
| joint crop | n4std         | 0.835        | 0.751        | 0.084 (0.062–0.105) | 24 min     |
| joint crop | n4std + CLAHE | 0.831        | 0.751        | 0.080 (0.058–0.101) | 26 min     |

- A gap of about 0.08 AUC between seen and unseen sites exists in every configuration (CI excludes 0).
- N4, CLAHE and the joint crop do **not** close it.
- The joint crop matches full-image AUC at **half the training cost**.

## Pipeline (`notebooks/`)

Each notebook exists as a `.py` file (`# %%` cells) and as a `.ipynb`. All were run on Kaggle (2× T4 GPU for training).

| Notebook | Step                                                                                                     |
| -------- | -------------------------------------------------------------------------------------------------------- |
| 03       | Data checks                                                                                              |
| 04       | Preprocessing pipeline (DICOM loading, resampling, N4, standardisation)                                  |
| 05       | Study metadata                                                                                           |
| 06       | Pseudo-sites (from report language / scanner) and train / val / internal / external splits               |
| 07       | Weak labels: 12 findings extracted from the radiology reports with an LLM, checked against expert labels |
| 08       | Preprocessed cache: 3 planes × 16 slices × 384×384 px (0.5 mm), `std` and `n4std`                        |
| 09       | Baseline classifier: 2.5D ResNet-18 per plane, full image, 3 variants                                    |
| 10       | Anatomy-guided classifier: Otsu bone mask → 128 mm crop around the joint, 3 variants                     |
| 11       | Demo: one study end to end (images, bone mask, crop, predictions of both models)                         |

Kaggle inputs: the competition data plus the outputs of the earlier notebooks (attach them as notebook inputs).

## Other folders

- `dashboard/`: results tables (CSV) and the dashboard page

## Data

RSNA Knee Abnormality Detection (Kaggle). The data is not redistributed here; follow the competition's data-use terms.
