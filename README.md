# CFCA-I V3.3 + GateAuxVis + DeepOCR + LoRA-KD (`MFND-DCL` Audit & Enhancements)

Clean, zero-leakage multimodal fake news detection built upon **MFND-DCL** (*Multimodal Fake News Detection based on Dual Contrastive Learning*, Qian et al., 2026, *Information Processing & Management* 63, 104812). We reproduce the official codebase ([chenyujia-max/MFND-DCL](https://github.com/chenyujia-max/MFND-DCL)), audit its undisclosed temporal/leakage/layout artifacts, and introduce **Learned Sigmoid Auxiliary-Vision Gating (`GateAuxVis`)**, **In-Image RapidOCR & Deep Mismatch Consistency (`DeepOCR`)**, **Decoupled Rank-4 LoRA + Mutual KL Distillation**, and **Claim-Focused Fine-Grained Alignment (`CFCA-I V3.3`)**.

---

## 1. Repository Structure

```text
MFND_dcl/
├── code/
│   ├── data_prep/      # Dataset splitting, LND-fixed ViT-H/14 & PHEME extraction, RapidOCR caches
│   ├── models/         # MFND-DCL baseline, CFCA-I modules, Unified V3.3 model, bounded DCL losses
│   ├── training/       # Weibo V3.2/V3.3 & PHEME JointOCR multi-seed trainers, sweeps, ablations
│   └── evaluation/     # Stage 0 audits, per-seed Holm-McNemar, 10k bootstrap, Event-Disjoint eval
├── configs/            # Clean (drop_temporal=true) & Meta (extra_dim=2) YAML configurations
├── docs/
│   ├── METHODOLOGY.md  # Mathematical formulations, novelty breakdown & negative-result ablations
│   └── audits/         # Code-level forensic audit of Qian et al. (2026) & NLD->LND fix
├── results/
│   ├── COMPARISON_TABLES.md            # Markdown tables vs. Base Paper (Tables 3–5) & Keep/Drop guide
│   └── FINAL_UNIFIED_RESULTS_REPORT.txt# Full 5-seed metrics, ensembles, CIs & confusion matrices
├── visualizations/     # 300-DPI benchmark figures & gen_paper_diagrams.py plotting script
├── requirements.txt
└── SECURITY.md
```

---

## 2. Architecture (`CFCA-I V3.3`)

![Architecture Diagram](visualizations/architecture_cfca_v33.png)

Full mathematical derivations and negative-result ablations (`SAHN-DCL`, hard aux removal, decoupled RoBERTa on PHEME) are documented in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## 3. Verified Forensic Audits (Why Base Numbers Were Inflated)

Code-level inspection ([docs/audits/AUDIT.md](docs/audits/AUDIT.md)) confirmed five critical methodological issues:

1. **Undisclosed Temporal Shortcut (`MFND-DCL.py` L192–228, L253 & `split_dataset.py` L19–25):** Cyclical hour features $[\sin(2\pi h/24), \cos(2\pi h/24)]$ are concatenated onto both 1024-d embeddings (`input_dim = 1026`), with Unix-ms parse fallback `hour=14` hitting **996/996 (100%)** real test posts vs. **68/1000 (6.8%)** fake test posts (**90.48%** accuracy from timestamp alone).
2. **Test-Set Early Stopping Leakage (`MFND-DCL.py` L316–345, L444–458):** `val_data` is loaded but never passed to `train_and_evaluate()`; checkpoints select directly on `test_loader`.
3. **Backbone & Seed Mismatch (`split_dataset.py` L16, `MFND-DCL.py` L17–19):** Paper text cites `CLIP ViT-B/16` (`512-d`, seed `129`), whereas the script uses `Chinese-CLIP ViT-H/14` (`1024-d`). We report **5 seeds `[42, 123, 129, 2024, 3407]`**.
4. **PHEME Split Overlap:** Legacy caches shared **572 test-in-train (`39.4%`)** and **82 test-in-val** IDs; enforced strict **zero-overlap split (`3,889 / 556 / 1,112`)** ([code/data_prep/preprocess_pheme.py](code/data_prep/preprocess_pheme.py)).
5. **Visual Transformer `NLD` vs. `LND` Fix:** Added `x.permute(1, 0, 2)` around `cn_clip` `VisualTransformer` ([code/data_prep/extract_full_v3_weibo.py](code/data_prep/extract_full_v3_weibo.py)) so zero label context leaks across extraction batches.

---

## 4. Verified Two-Tier Results (`5 Seeds`, Mean ± Std)

![Weibo Two-Tier Comparison](visualizations/fig1_weibo_two_tier_comparison.png)

### A. Weibo Tier 1 — Strict Clean Multimodal (`drop_temporal=True`, 0 Meta, 0 Leak)

| Model | Acc (%) | Macro F1 (%) | Real F1 | Fake F1 | Δ vs Clean Base (`M0a`) | 5-Seed Ensemble* |
|---|---:|---:|---:|---:|---|---:|
| `M0a` Clean Baseline (`MFND-DCL`) | 89.25 ± 0.39 | 89.25 ± 0.39 | 89.37 | 89.12 | Reference | — |
| `V32_Clean_Fixed` (`CFCA-I V3.2`) | 89.83 ± 0.60 | 89.82 ± 0.60 | 90.03 | 89.61 | +0.58% (`p=0.252`) | 90.43% |
| `V32_LoRA_KD_Fixed` | 90.26 ± 0.42 | 90.26 ± 0.42 | 90.41 | 90.10 | +1.01% | 90.88% |
| `V32_OCR_Fixed` | 90.60 ± 0.30 | 90.60 ± 0.30 | 90.61 | 90.59 | +1.35% (`p=5.8e-3`, `2/5` Holm) | 90.93% |
| `V32_OCR_LoRA_Fixed` (`V3.2 Best`) | 90.93 ± 0.27 | 90.93 ± 0.27 | 91.00 | 90.86 | +1.68% (`p=6.0e-4`, `4/5` Holm) | 91.73% |
| `V33_NoAuxVis` (Hard drop Swin+ViT) | 90.80 ± 0.13 | 90.80 ± 0.13 | 90.91 | 90.69 | +1.55% | 91.63% |
| `V33_DeepOCR` (`+L_inc_ocr + z_text`) | 90.98 ± 0.28 | 90.98 ± 0.28 | 90.99 | 90.98 | +1.73% (Disjoint **90.10%**) | 91.88% |
| `V33_GroupVal` (Cluster Val, Peak **91.83%**) | 91.14 ± 0.49 | 91.14 ± 0.49 | 91.22 | 91.06 | +1.89% (`p=0.00`, `4/5` Holm) | 91.53% |
| **`V33_GateAuxVis` (Best Clean V3.3)** | **91.16 ± 0.30** | **91.16 ± 0.30** | **91.23** | **91.09** | **+1.91%** (`p=2.0e-4`, **`4/5` Holm**) | **91.98%** |

### B. Weibo Tier 2 — Apples-to-Apples `+2D Temporal Meta` Protocol (Zero Test Leak)

| Model (`+2D Cyclical Hour Meta`) | Acc (%) | Macro F1 (%) | Real F1 | Fake F1 | Δ vs Paper / `M0` | 5-Seed Ensemble* |
|---|---:|---:|---:|---:|---|---:|
| Qian et al. (2026) Base Paper (`+TestLeak`, `s129`) | 95.50 | 95.50 | 95.30 | 95.70 | Reference | — |
| `M0` Reproduction (Val Split, 5 seeds) | 95.97 ± 0.37 | 95.97 ± 0.37 | 95.99 | 95.95 | +0.47% vs Paper | — |
| `V32_OCR_LoRA_Meta_Fixed` | 96.56 ± 0.15 | 96.56 ± 0.15 | 96.54 | 96.59 | +1.06% Paper / +0.59% `M0` (`p=0.089`) | **96.99%** |
| **`V33_Meta` (Best +Meta V3.3)** | **96.69 ± 0.19** | **96.69 ± 0.19** | **96.65** | **96.73** | **+1.19% Paper / +0.72% `M0` (`p=0.041 < 0.05`)** | 96.84% |

*\*5-Seed Probability Ensembles reported separately from single-model Mean ± Std (`ddof=1`).*

### C. Event-Disjoint Weibo (`N=1,265`) & PHEME Zero-Overlap (`N=1,112`)

![Ablation, Event-Disjoint, and PHEME](visualizations/fig2_ablation_and_pheme.png)
![5-Seed Stability](visualizations/fig3_per_seed_stability.png)
![Confusion Matrices and Error Reduction](visualizations/fig4_confusion_matrices_and_error_reduction.png)

- **Event-Disjoint Weibo (`N=1,265`):** `M0a` (`87.75%`) → `V32_OCR_LoRA_Fixed` (`89.91%`) → `V33_GateAuxVis` (`90.07%`, `4/5` Holm) → **`V33_DeepOCR` (`90.10 ± 0.42%`, `+2.36%`, `4/5` Holm)**.
- **PHEME Zero-Overlap (`3,889 / 556 / 1,112`):** `MFND-DCL Clean` (`85.63 ± 0.62%` Acc, `79.83%` Fake F1, `84.34%` MacF1) → `PHEME_Unified` (`88.04 ± 0.26%`) → **`PHEME_V33_JointOCR` (`88.35 ± 0.37%` Acc, `82.28%` Fake F1, `86.80%` MacF1; 5-seed Ens `88.85%`; `+2.72%`, `boot p=8.0e-4`, `4/5` Holm)**.

Complete tables and Keep/Drop guidance are in [results/COMPARISON_TABLES.md](results/COMPARISON_TABLES.md) and [results/FINAL_UNIFIED_RESULTS_REPORT.txt](results/FINAL_UNIFIED_RESULTS_REPORT.txt).

---

## 5. Reproducing the Pipeline

```bash
# 1. Stage 0 Forensic Audit
python code/evaluation/run_stage0_audit.py

# 2. Extract Clean Multi-Backbone & RapidOCR Features (Weibo & PHEME)
python code/data_prep/extract_full_v3_weibo.py --raw_dir ../weibo_raw --data_dir ../data/weibo --out_root ../data/weibo/full_v3
python code/data_prep/extract_ocr_weibo.py --raw_dir ../weibo_raw --data_dir ../data/weibo --out_root ../data/weibo/full_v3
python code/data_prep/extract_ocr_pheme.py --data_dir ../data/pheme --out_root ../data/pheme/full_v3

# 3. Train Best Clean Weibo Model (V33_GateAuxVis) & PHEME Model (PHEME_V33_JointOCR)
python code/training/train_unified_cfca_sahn.py \
  --run_name V33_GateAuxVis --v3_root ../data/weibo/full_v3 --data_root ../data/weibo \
  --roberta_path hfl/chinese-roberta-wwm-ext --tok_max_len 160 \
  --use_ema --use_ocr --gate_aux_vis --lora_r 4 --lora_lr 1.5e-4 \
  --decoupled_rob --uncertainty_gate --lam_kd 0.20 --seed 42

python code/training/train_pheme_unified.py \
  --run_name PHEME_V33_JointOCR --v3_root ../data/pheme/full_v3 --data_root ../data/pheme \
  --use_ocr --ocr_deep --lam_inc_ocr 0.08 --gate_aux_vis --min_epochs 10 --seed 42

# 4. Evaluate Per-Seed Holm-McNemar, 10k Bootstrap & Event-Disjoint Generalization
python code/evaluation/eval_final_stats.py --weibo_csv ../data/weibo/weibo_test.csv --pheme_labels ../data/pheme/full_v3/test/labels.npy --pred_dir ./predictions
python code/evaluation/eval_event_disjoint.py --v3_root ../data/weibo/full_v3 --weibo_csv ../data/weibo/weibo_test.csv --pred_dir ./predictions
```
