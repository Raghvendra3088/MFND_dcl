# MFND-DCL Enhancements, Forensic Audits & Clean Benchmarks (`CFCA-I V3.3`)

Zero-leakage multimodal fake news detection built upon **MFND-DCL** (*Multimodal Fake News Detection based on Dual Contrastive Learning*, Qian et al., 2026, *Information Processing & Management* 63, 104812; [chenyujia-max/MFND-DCL](https://github.com/chenyujia-max/MFND-DCL)).

Each implementation pipeline is organized as a **self-contained directory** with its own runnable `code/`, verified `results/`, dedicated `visualizations/`, and `README.md`.

---

## 1. Repository Structure (Pipeline-Wise Organization)

| Folder | Pipeline / Stage | Headline Verified Result (`5 Seeds`) | Contents |
|---|---|---|---|
| [01_base_paper_reproduction_and_audit/](01_base_paper_reproduction_and_audit/) | Base Paper Reproduction & Stage 0 Audit | `M0`: `95.97 ± 0.37%` / `M0a` Clean: `89.25 ± 0.39%` / Time Probe: `90.48%` | `code/`, `results/`, `visualizations/` |
| [02_sahn_dcl/](02_sahn_dcl/) | `SAHN-DCL` Hard-Negative + Bounded $\tau$ | `E4`: `96.29 ± 0.28%` (n.s. `p=0.316`); clamped $\tau \in [0.05, 0.50]$ carried forward | `code/`, `results/`, `visualizations/` |
| [03_cfca_i_v1_v2_token_patch/](03_cfca_i_v1_v2_token_patch/) | Token-Patch `CFCA-I V1/V2` + `NLD->LND` Fix | Restored `clip_img_cls std`: `1.89e-05 -> 0.0240`; Dual-Max `L_FG` proof | `code/`, `results/`, `visualizations/` |
| [04_ocr_lora_kd_v32/](04_ocr_lora_kd_v32/) | `CFCA-I V3.2`: RapidOCR + Decoupled Rank-4 LoRA-KD | Clean Weibo: `90.93 ± 0.27%` (`91.73%` Ens.); Disjoint: `89.91 ± 0.35%` | `code/`, `results/`, `visualizations/` |
| [**05_cfca_v33_gateaux_deepocr_pheme/**](05_cfca_v33_gateaux_deepocr_pheme/) | **Best Clean Pipeline (`CFCA-I V3.3`)** | **Weibo Clean `V33_GateAuxVis`: `91.16 ± 0.30%` (`91.98%` Ens.); Disjoint `V33_DeepOCR`: `90.10 ± 0.42%`; `V33_GroupVal` Peak `91.83%`; PHEME `PHEME_V33_JointOCR`: `88.35 ± 0.37%` (`88.85%` Ens.)** | `code/`, `results/`, `visualizations/` |
| [**06_temporal_meta_tier2/**](06_temporal_meta_tier2/) | **Tier 2 `+2D Cyclical Hour Meta` Pipeline** | **`V33_Meta`: `96.69 ± 0.19%` (`+1.19%` vs Paper, `boot p=0.041 < 0.05` vs `M0`); `V32_OCR_LoRA_Meta_Fixed` Ens.: `96.99%`** | `code/`, `results/`, `visualizations/` |

---

## 2. Architecture & Master Comparison vs. Base Paper

![Architecture CFCA-I V3.3](05_cfca_v33_gateaux_deepocr_pheme/visualizations/architecture_cfca_v33.png)
![Two-Tier Weibo Comparison](05_cfca_v33_gateaux_deepocr_pheme/visualizations/fig1_weibo_two_tier_comparison.png)

| Tier / Benchmark | Model | Acc (%) | Macro F1 (%) | Real / Fake F1 | 5-Seed Ens.* | Significance (`Holm` / `Bootstrap`) |
|---|---|---:|---:|---|---:|---|
| Base Paper (Reported) | Qian et al. (2026, `+Time +TestLeak`, `s129`) | 95.50 | 95.50 | 95.30 / 95.70 | — | Reference |
| **Weibo Tier 2 (`+Meta`)** | `M0` Reproduction (Val Split, 5 seeds) | 95.97 ± 0.37 | 95.97 ± 0.37 | 95.99 / 95.95 | — | `+0.47%` vs Paper |
| **Weibo Tier 2 (`+Meta`)** | `V32_OCR_LoRA_Meta_Fixed` (`V3.2 +Meta`) | 96.56 ± 0.15 | 96.56 ± 0.15 | 96.54 / 96.59 | **96.99%** | `+1.06%` vs Paper (`2.5×` lower std) |
| **Weibo Tier 2 (`+Meta`)** | **`V33_Meta` (`Ours Best +Meta V3.3`)** | **96.69 ± 0.19** | **96.69 ± 0.19** | **96.65 / 96.73** | 96.84% | **`+1.19%` vs Paper (`+0.72%`, `p=0.041 *` vs `M0`)** |
| **Weibo Tier 1 (Clean)** | `M0a` Clean Baseline (`0 Meta, 0 Leak`) | 89.25 ± 0.39 | 89.25 ± 0.39 | 89.37 / 89.12 | — | Clean Reference |
| **Weibo Tier 1 (Clean)** | `V32_OCR_LoRA_Fixed` (`V3.2 Best Clean`) | 90.93 ± 0.27 | 90.93 ± 0.27 | 91.00 / 90.86 | 91.73% | `+1.68%` (`p=6e-4`, `4/5` Holm) |
| **Weibo Tier 1 (Clean)** | `V33_DeepOCR` (Disjoint Peak **90.10%**) | 90.98 ± 0.28 | 90.98 ± 0.28 | 90.99 / 90.98 | 91.88% | `+2.36%` on unseen events (`4/5` Holm) |
| **Weibo Tier 1 (Clean)** | `V33_GroupVal` (Cluster Val, Peak **91.83%**) | 91.14 ± 0.49 | 91.14 ± 0.49 | 91.22 / 91.06 | 91.53% | `+1.89%` (`p=0.00`, `4/5` Holm) |
| **Weibo Tier 1 (Clean)** | **`V33_GateAuxVis` (`Ours Best Clean V3.3`)** | **91.16 ± 0.30** | **91.16 ± 0.30** | **91.23 / 91.09** | **91.98%** | **`+1.91%` (`p=2e-4`, `4/5` Holm)** |
| **PHEME 0-Overlap** | `PHEME_Clean_MFNDDCL` (`3,889/556/1,112`) | 85.63 ± 0.62 | 84.34 ± 0.57 | Fake F1 `79.83 ± 0.59` | — | Clean PHEME Reference |
| **PHEME 0-Overlap** | **`PHEME_V33_JointOCR` (`+OCR+Deep+Gate`)** | **88.35 ± 0.37** | **86.80 ± 0.39** | Fake F1 **`82.28 ± 0.49`** | **88.85%** | **`+2.72%` (`p=8e-4`, `4/5` Holm)** |

*\*5-Seed Probability Ensembles are reported separately from single-model Mean ± Std (`ddof=1`).*

#### OCR 
stands for Optical Character Recognition. It extracts readable text from an image.
A normal image encoder extracts visual features, but it does not necessarily make the text inside an
image explicitly available to your model.
OCR provides an additional textual representation
