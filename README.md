# CFCA-I V3.2 & MFND-DCL Integrity Audit

Clean, zero-leakage multimodal fake news detection built upon **MFND-DCL** (*Multimodal Fake News Detection via Dual Contrastive Learning*, Qian et al., 2026), introducing **Claim-Focused Cross-Modal Alignment & Inconsistency Detection (CFCA-I V3.2)** alongside a reproducible forensic audit of the base paper's codebase ([chenyujia-max/MFND-DCL](https://github.com/chenyujia-max/MFND-DCL)).

---

## 1. Key Findings: Base Paper Code Audit

Inspecting the official released implementation ([chenyujia-max/MFND-DCL](https://github.com/chenyujia-max/MFND-DCL)) identified four methodological issues affecting reported numbers (see [docs/audits/AUDIT.md](docs/audits/AUDIT.md) and [docs/audits/AUDIT.txt](docs/audits/AUDIT.txt)):

1. **Undisclosed Temporal Shortcut (`MFND-DCL.py` L192–228, L253 & `split_dataset.py` L19–25):**
   Cyclical hour features `[sin(2*pi*hour/24), cos(2*pi*hour/24)]` are concatenated onto both 1024-d CLIP text and image vectors (`input_dim = 1026`). Because Unix-ms timestamps in the real-news files fail `datetime.strptime(..., '%Y-%m-%d %H:%M')`, `split_dataset.py` falls back to `datetime.now().hour` (`14`) for **100% of real test tweets (`996/996`)** vs. **6.8% of fake test tweets (`68/1000`)**. A 2-D timestamp-only classifier achieves **90.48%** test accuracy without reading text or images.
2. **Test-Set Early Stopping Leakage (`MFND-DCL.py` L316–345, L444–458):**
   `main()` loads `val_data` from pickle but calls `train_and_evaluate(train_data, test_data, ...)` and selects checkpoints directly on `test_loader`.
3. **Backbone & Seed Discrepancy (`split_dataset.py` L16, `MFND-DCL.py` L17–19):**
   The paper text reports `CLIP ViT-B/16` (512-d) with a single seed (`129`), whereas the released script extracts `Chinese-CLIP ViT-H-14` (`1024-d`).
4. **PHEME Cache Split Overlap:**
   Legacy cached `data/pheme/features/{train,val,test}` splits contain **572 test-in-train (`39.4%`)** and **82 test-in-val** duplicate `tweet_id`s across `5,557` unique tweets. We construct a strict **zero-overlap split (`3,889 / 556 / 1,112`)** (`preprocess_pheme.py`).

---

## 2. Main Results (5 Seeds: `[42, 123, 129, 2024, 3407]`, Mean ± Std)

All significance tests below are computed from saved per-seed prediction arrays (`N=1,996`/seed on Weibo; `N=1,112`/seed on PHEME) via `eval_final_stats.py` using **per-seed exact McNemar tests (Holm-Bonferroni corrected across 5 seeds)** and **10,000-resample item-level paired bootstrap** (never pooled across seeds).

### A. Weibo Benchmark — Two-Tier Honest Comparison

| Model | Protocol (`drop_temporal`, Leak-Free) | Acc (%) | Macro F1 (%) | Real F1 | Fake F1 | Δ vs Clean Baseline (`M0a`) |
|---|---|---|---|---|---|---|
| Qian et al. (2026) Reported | `+Timestamp`, `+TestLeak` (seed 129) | 95.50 | 95.50 | 95.30 | 95.70 | — |
| `M0` Reproduction (Val Split) | `+Timestamp` (`extra_dim=2`), No Leak | 95.97 ± 0.37 | 95.97 ± 0.37 | 95.99 | 95.95 | — |
| **`M0a` Clean Baseline (`MFND-DCL`)** | **Clean (`drop_temporal=True`, 0 meta, No Leak)** | **89.25 ± 0.39** | **89.25 ± 0.39** | **89.37** | **89.12** | Reference |
| `E0v2` (V2 Clean Base, `lam_fg=0`) | Clean (`extra_dim=0`), No Leak | 91.24 ± 0.33 | 91.23 ± 0.32 | 91.00 | 91.47 | +1.99% |
| `M5a` (`CFCA-I V1`, `L=64` tokens) | Clean (`extra_dim=0`), No Leak | 92.07 ± 0.54 | 92.07 ± 0.54 | 91.92 | 92.22 | +2.82% |
| `E4v2` (`CFCA-I V2`, `k=3`, `LayerNorm`, CosLR) | Clean (`extra_dim=0`), No Leak | 94.27 ± 0.43 | 94.27 ± 0.43 | 94.21 | 94.32 | +5.02% |
| `Unified V3.2 + RoBERTa` | Clean (`extra_dim=0`), No Leak | 94.96 ± 0.59 | 94.96 ± 0.59 | 95.03 | 94.89 | +5.71% |
| **`CFCA-I V3.2 Unified` (`--no_roberta`, Ours)** | **Clean (`extra_dim=0`), No Leak** | **95.58 ± 0.35** | **95.58 ± 0.35** | **95.55** | **95.62** | **+6.33%** (`p=0.00` boot, `5/5` Holm) |

*Apples-to-apples `+2D Temporal Meta` tier (without test leakage):*
- `Unified V3.2 Best + Meta`: **98.12 ± 0.19%** Acc / Macro F1 (`+2.15%` over `M0`, `+2.62%` over Base Paper)
- `Unified V3.2 + RoBERTa + Meta`: **98.24 ± 0.28%** Acc / Macro F1 (`+2.26%` over `M0`, bootstrap `p=0.00`, `5/5` Holm sig, max `p=1.57e-04`)

### B. Weibo Clean Component Ablation (`drop_temporal=True`, `full_v3` `L=160` + Multi-Image)

| Variant | Acc (%) | Std | Real F1 | Fake F1 | Δ vs Full | Paired Bootstrap 95% CI / Per-Seed Holm |
|---|---|---|---|---|---|---|
| **`CFCA-I V3.2 Unified` (Full Clean)** | **95.58 ± 0.35** | 0.35 | 95.55 | 95.62 | — | Reference |
| `w/o Dual-Max L_FG` (`--no_fg`) | 95.07 ± 0.72 | 0.72 | 95.01 | 95.13 | -0.51% (2.1× std) | `[+0.11, +0.91]`, boot `p=1.04e-02`, Holm `0/5` |
| `w/o Inconsistency L_inc` (`--no_inc`) | 94.96 ± 0.38 | 0.38 | 94.97 | 94.95 | -0.62% | `[+0.23, +1.02]`, boot `p=1.40e-03`, Holm `1/5` |
| `+ Fine-Tuned RoBERTa-Base` | 94.96 ± 0.59 | 0.59 | 95.03 | 94.89 | -0.62% (overfits) | — |
| `w/o SAHN-DCL` (`--no_sahn`, footnote) | 95.46 ± 0.46 | 0.46 | 95.42 | 95.50 | -0.12% (n.s.) | Overlapping / non-significant |

*(Legacy `M2–M6` runs in `train_cfcai.py` ran with `drop_temporal=False` and are therefore omitted from clean comparisons; standalone `SAHN-DCL` and `RoViT` variants did not improve over clean baselines and are excluded from headline claims.)*

### C. PHEME Benchmark — Deduplicated Zero-Overlap Split (`3,889 / 556 / 1,112`)

| Model (5 Seeds, 0 Tweet Overlap) | Acc (%) | Fake F1 (%) | Macro F1 (%) | Δ Acc vs Clean Baseline |
|---|---|---|---|---|
| `MFND-DCL` Clean (Base Paper Model) | 85.63 ± 0.62 | 79.83 ± 0.59 | 84.34 ± 0.57 | Reference |
| **`PHEME_Unified` (`--min_epochs 10` + `has_img` routing)** | **88.04 ± 0.26** | **81.85 ± 0.37** | **86.46 ± 0.28** | **+2.41%** (`[+0.79, +4.01]`, boot `p=3.20e-03`, `4/5` Holm sig) |

---

## 3. Architecture & Methodology Changes (`CFCA-I V3.2`)

1. **Full-Length & Multi-Image Feature Cache (`extract_full_v3_weibo.py`, `extract_pheme_v3.py`):**
   Extends Chinese-CLIP text token length from `L=64` to `L=160`, averages spatial patch & CLS embeddings across all attached images per post, and adds frozen multi-backbone visual representations (`Swin-Base` + `ViT-Base`).
2. **Fine-Grained Claim-Focused Cross-Modal Alignment (`unified_cfca_sahn.py`):**
   - Learnable Claim/Region importance heads weighting bidirectional 4-head Gated Cross-Attention (`t <-> v`).
   - Symmetric Dual-Max fine-grained alignment loss ($\mathcal{L}_{FG}$) with clamped learnable temperature $\tau \in [0.05, 0.50]$.
   - Self-supervised Inconsistency Detection head ($\mathcal{L}_{inc}$) contrasting real news pairs against cross-post mismatches.
3. **Training Stabilization & Leakage Prevention (`train_unified_cfca_sahn.py`, `train_pheme_unified.py`):**
   - `LayerNorm` classifiers, reduced `patch_mask_k=3` (6%), cosine warmup schedule, EMA evaluation, and `--min_epochs 10` warmup checkpoint guard on PHEME alongside `has_img` routing for text-only tweets.
   - Explicit runtime verification (`[VERIFY] drop_temporal=True, extra_dim=0, use_roberta=...`) and `--no_roberta` tokenizer bypass.

---

## 4. Reproducing & Verifying

See [configs/clean.yaml](configs/clean.yaml) and [configs/meta.yaml](configs/meta.yaml) for canonical hyperparameters, and [docs/results/FINAL_UNIFIED_RESULTS_REPORT.txt](docs/results/FINAL_UNIFIED_RESULTS_REPORT.txt) for complete tables.

```bash
# 1. Stage 0 Integrity Audit (schema, overlap, temporal probe)
python run_stage0_audit.py

# 2. Extract full_v3 multi-backbone caches
python extract_full_v3_weibo.py
python extract_pheme_v3.py

# 3. Train CFCA-I V3.2 Clean Best on Weibo (seed 42 example)
python train_unified_cfca_sahn.py --run_name Unified_V32_NoRoBERTa --no_roberta --seed 42

# 4. Train Stabilized PHEME_Unified (seed 42 example)
python train_pheme_unified.py --run_name PHEME_Unified --min_epochs 10 --seed 42

# 5. Reproduce per-seed Holm McNemar & 10k Paired Bootstrap metrics from saved .npy predictions
python eval_final_stats.py \
  --weibo_csv ../data/weibo/weibo_test.csv \
  --pheme_labels ../data/pheme/full_v3/test/labels.npy \
  --pred_dir ./predictions
```
