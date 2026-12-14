# Complete Benchmark Tables & Model Selection Guide vs. Base Paper (`MFND-DCL`)

All metrics below are **5-seed Mean ± Sample Std (`ddof=1`, seeds `[42, 123, 129, 2024, 3407]`)** evaluated strictly under zero test leakage and zero batch-mixing (`VisualTransformer` `NLD->LND->NLD` fixed), alongside **per-seed exact two-sided Holm-Bonferroni McNemar** and **10,000-resample paired bootstrap** (`code/evaluation/eval_final_stats.py`).

---

## Table 1 — Base Paper (`Qian et al., 2026`, Tables 3–5) vs. Our Verified Two-Tier Weibo Results (`N_test = 1,996`)

| Tier / Protocol | Model | Seed / Val Protocol | Acc (%) | Macro F1 (%) | Fake F1 (%) | Real F1 (%) | Δ vs Reference | 5-Seed Ens.* |
|---|---|---|---:|---:|---:|---:|---|---:|
| **Paper (Reported)** | Qian et al. (`MFND-DCL`, Table 3) | `+2D Meta` (in code) + `TestLeak`, `s129` | 95.50 | 95.50 | 95.70 | 95.30 | Reference | — |
| **Paper Ablation** | `w/o GCA DCL` / `w/o DCL` (Table 5) | Same as above | 92.70 / 93.86 | — | 92.81 / 93.90 | 92.57 / 93.81 | — | — |
| **Tier 2 (`+Meta`, Fixed)** | `M0_Meta_Base` (Base Paper Repro.) | `+2D Meta`, Held-out Val, 5 seeds | 95.97 ± 0.37 | 95.97 ± 0.37 | 95.95 | 95.99 | `+0.47%` vs Paper | — |
| **Tier 2 (`+Meta`, Fixed)** | `V32_Clean_Meta_Fixed` | `+2D Meta`, Held-out Val, 5 seeds | 96.13 ± 0.54 | 96.13 ± 0.54 | 96.15 | 96.12 | `+0.63%` vs Paper | 96.54% |
| **Tier 2 (`+Meta`, Fixed)** | `V32_OCR_Meta_Fixed` | `+2D Meta`, Held-out Val, 5 seeds | 96.27 ± 0.47 | 96.27 ± 0.47 | 96.32 | 96.22 | `+0.77%` vs Paper | 96.34% |
| **Tier 2 (`+Meta`, Fixed)** | `V32_OCR_LoRA_Meta_Fixed` | `+2D Meta`, Held-out Val, 5 seeds | 96.56 ± 0.15 | 96.56 ± 0.15 | 96.59 | 96.54 | `+1.06%` Paper / `+0.59%` `M0` (`p=0.089` n.s.) | **96.99%** |
| **Tier 2 (`+Meta`, Fixed)** | **`V33_Meta` (Ours Best +Meta)** | **`+2D Meta`, Held-out Val, 5 seeds** | **96.69 ± 0.19** | **96.69 ± 0.19** | **96.73** | **96.65** | **`+1.19%` Paper / `+0.72%` `M0` (`p=0.041*`)** | 96.84% |
| **Tier 1 (Clean, 0 Meta)** | `M0a_Clean_Base` (`MFND-DCL` Clean) | `extra_dim=0`, Held-out Val, 5 seeds | 89.25 ± 0.39 | 89.25 ± 0.39 | 89.12 | 89.37 | Clean Reference | — |
| **Tier 1 (Clean, 0 Meta)** | `V32_Clean_Fixed` | `extra_dim=0`, Held-out Val, 5 seeds | 89.83 ± 0.60 | 89.82 ± 0.60 | 89.61 | 90.03 | `+0.58%` (`p=0.252`, `0/5` Holm) | 90.43% |
| **Tier 1 (Clean, 0 Meta)** | `V32_OCR_GroupVal` (High-Reg `0.4/5e-3`) | `extra_dim=0`, Cluster Val, 5 seeds | 89.93 ± 0.63 | 89.93 ± 0.63 | 89.80 | 90.06 | `+0.68%` | — |
| **Tier 1 (Clean, 0 Meta)** | `V32_LoRA_KD_Fixed` | `extra_dim=0`, Held-out Val, 5 seeds | 90.26 ± 0.42 | 90.26 ± 0.42 | 90.10 | 90.41 | `+1.01%` | 90.88% |
| **Tier 1 (Clean, 0 Meta)** | `V32_OCR_Fixed` | `extra_dim=0`, Held-out Val, 5 seeds | 90.60 ± 0.30 | 90.60 ± 0.30 | 90.59 | 90.61 | `+1.35%` (`p=0.0058`, `2/5` Holm) | 90.93% |
| **Tier 1 (Clean, 0 Meta)** | `V32_OCR_FN_Fixed` (FN-DCL ablation) | `extra_dim=0`, Held-out Val, 5 seeds | 90.65 ± 0.31 | 90.65 ± 0.31 | 90.62 | 90.68 | `+1.40%` (`+0.05%` vs OCR n.s.) | 90.83% |
| **Tier 1 (Clean, 0 Meta)** | `V32_OCR_LoRA_Fixed` (`V3.2 Best`) | `extra_dim=0`, Held-out Val, 5 seeds | 90.93 ± 0.27 | 90.93 ± 0.27 | 90.86 | 91.00 | `+1.68%` (`p=6e-4`, `4/5` Holm) | 91.73% |
| **Tier 1 (Clean, 0 Meta)** | `V33_NoAuxVis` (Hard drop Swin/ViT) | `extra_dim=0`, Held-out Val, 5 seeds | 90.80 ± 0.13 | 90.80 ± 0.13 | 90.69 | 90.91 | `+1.55%` | 91.63% |
| **Tier 1 (Clean, 0 Meta)** | `V33_Clean` (`Gate+Deep+Top3Avg`) | `extra_dim=0`, Held-out Val, 5 seeds | 90.81 ± 0.33 | 90.81 ± 0.33 | 90.77 | 90.85 | `+1.56%` | 91.53% |
| **Tier 1 (Clean, 0 Meta)** | `V33_DeepOCR` (`+L_inc_ocr + z_text`) | `extra_dim=0`, Held-out Val, 5 seeds | 90.98 ± 0.28 | 90.98 ± 0.28 | 90.98 | 90.99 | `+1.73%` | 91.88% |
| **Tier 1 (Clean, 0 Meta)** | `V33_GroupVal` (Clean Cluster Val) | `extra_dim=0`, Cluster Val, 5 seeds | 91.14 ± 0.49 | 91.14 ± 0.49 | 91.06 | 91.22 | `+1.89%` (`p=0.00`, `4/5`, Peak **91.83%**) | 91.53% |
| **Tier 1 (Clean, 0 Meta)** | **`V33_GateAuxVis` (Ours Best Clean V3.3)** | **`extra_dim=0`, Held-out Val, 5 seeds** | **91.16 ± 0.30** | **91.16 ± 0.30** | **91.09** | **91.23** | **`+1.91%` (`p=2e-4`, `4/5` Holm)** | **91.98%** |

---

## Table 2 — Strict Event-Disjoint Generalization (`code/evaluation/eval_event_disjoint.py`)

Cross-split Weibo audit (`cos_text >= 0.85` or `cos_img >= 0.90`): `1,265` Strict Event-Disjoint (`63.4%`) vs. `731` Near-Duplicate (`36.6%`).

| Model (Clean Tier 1) | Full (`N=1,996`) | Strict Disjoint (`N=1,265`) | Near-Duplicate (`N=731`) | Disjoint Δ vs `M0a` (`Holm`) |
|---|---:|---:|---:|---|
| `M0a_Clean_Base` | 89.25 ± 0.39 | 87.75 ± 0.45 (`MacF1 87.61`) | 91.85 ± 0.47 | Reference |
| `V32_Clean_Fixed` | 89.83 ± 0.60 | 88.51 ± 0.74 (`MacF1 88.34`) | 92.12 ± 0.41 | +0.76% (`0/5` Holm) |
| `V32_OCR_Fixed` | 90.60 ± 0.30 | 89.39 ± 0.28 (`MacF1 89.29`) | 92.69 ± 0.60 | +1.64% (`1/5` Holm) |
| `V32_OCR_LoRA_Fixed` | 90.93 ± 0.27 | 89.91 ± 0.35 (`MacF1 89.81`) | 92.69 ± 0.44 | +2.17% (`2/5` Holm) |
| `V33_GroupVal` | 91.14 ± 0.49 | 90.06 ± 0.64 (`MacF1 89.95`) | 93.02 ± 0.42 | +2.31% (`4/5` Holm) |
| `V33_GateAuxVis` | **91.16 ± 0.30** | 90.07 ± 0.34 (`MacF1 89.96`) | **93.05 ± 0.51** | +2.32% (`4/5` Holm) |
| **`V33_DeepOCR`** | 90.98 ± 0.28 | **90.10 ± 0.42 (`MacF1 90.01`)** | 92.50 ± 0.31 | **+2.36% (`4/5` Holm)** |

---

## Table 3 — PHEME Benchmark (`Base Paper Table 4/5` vs. Deduplicated Zero-Overlap `3,889 / 556 / 1,112`)

| Split / Audit Status | Model | Acc (%) | Fake F1 (%) | Macro F1 (%) | 5-Seed Ens. | Δ vs Clean Base (`Boot p` / `Holm`) |
|---|---|---:|---:|---:|---:|---|
| Legacy Overlapping Splits | Base Paper (`Table 4/5`, `s129`, unverified overlap) | 90.10 / 90.08 | 85.60 / 85.64 | 89.03 | — | *(Non-comparable split)* |
| **Strict Zero-Overlap (`N=1,112`)** | `PHEME_Clean_MFNDDCL` (5 seeds) | 85.63 ± 0.62 | 79.83 ± 0.59 | 84.34 ± 0.57 | — | Clean Reference |
| Strict Zero-Overlap | `PHEME_V33_OCR_LoRA` (`--decoupled_rob`) | 86.89 ± 0.12 | 80.07 ± 0.18 | 85.15 ± 0.05 | 87.14% | +1.26% (`p=0.076`, `0/5` n.s.) |
| Strict Zero-Overlap | `PHEME_V33_GateAux_OCR_LoRA` (`--decoupled_rob`) | 87.01 ± 0.34 | 80.18 ± 0.59 | 85.26 ± 0.40 | 87.41% | +1.38% (`p=0.053`, `0/5` n.s.) |
| Strict Zero-Overlap | `PHEME_Unified` (`min_ep=10 + has_img`) | 88.04 ± 0.26 | 81.85 ± 0.37 | 86.46 ± 0.28 | 88.40% | +2.41% (`p=3.2e-3`, `4/5`) |
| **Strict Zero-Overlap** | **`PHEME_V33_JointOCR` (`+OCR+DeepOCR+Gate`)** | **88.35 ± 0.37** | **82.28 ± 0.49** | **86.80 ± 0.39** | **88.85%** | **+2.72% (`p=8.0e-4`, `4/5` Holm)** |

---

## Table 4 — What to Present vs. Remove (Scientific Rigor Guide)

| Category | Specific Runs / Figures | Recommendation | Reason |
|---|---|---|---|
| **Headline Keep (Primary)** | `V33_GateAuxVis`, `V33_GroupVal`, `V33_DeepOCR`, `V33_Meta`, `PHEME_V33_JointOCR` vs. `M0a` / `M0` / `PHEME_Clean_MFNDDCL` / Base Paper | **PRESENT PROMINENTLY** | Zero batch leakage, zero test leakage, 5-seed Holm-McNemar & bootstrap verified, statistically significant improvements. |
| **Ablation Progression Keep** | `V32_Clean_Fixed`, `V32_LoRA_KD_Fixed`, `V32_OCR_Fixed`, `V32_OCR_LoRA_Fixed`, `V33_NoAuxVis`, `PHEME_Unified` | **KEEP IN ABLATION TABLE** | Quantifies each module's contribution (+LoRA-KD, +OCR, +GateAuxVis vs hard removal, Joint vs Decoupled RoB). |
| **Must Remove / Exclude** | Legacy `95.58%` Clean, `98.24%` +Meta, `E4` (`93.13%`), `E4v2` (`94.27%`), `M4` (`93.33%`), `SAHN E4` (`96.29%`) | **REMOVE FROM HEADLINES** | Inflated by pre-fix `NLD->LND` cross-image batch mixing (`clip_img_cls std=1.89e-05`) and/or accidental `drop_temporal=False`. |
| **Remove / Demote** | Pooled `N=9,980` McNemar (`p=1e-81`), `SAHN E6` (`89.87%`), `RoViT` (`85.17%`), `HN-RoViT` (`85.54%`) | **OMIT / DEMOTE** | Invalid pseudo-replicated stats or statistically non-significant side branches. |
