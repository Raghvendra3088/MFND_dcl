# 06 — Tier 2 `+2D Cyclical Hour Meta` Pipeline (`V32_OCR_LoRA_Meta_Fixed` & `V33_Meta`)

Direct apples-to-apples comparison against the base paper's actual GitHub code feature protocol (`MFND-DCL.py` L192–228, `input_dim=1026`, appending 2-D cyclical timestamp `[sin(2πh/24), cos(2πh/24)]`), **with test-set early stopping removed and `VisualTransformer` `NLD->LND` fixed**.

![Tier 2 +Meta Comparison vs Base Paper](visualizations/fig_meta_tier2_comparison.png)

## Why Two Models (`V32_OCR_LoRA_Meta_Fixed` & `V33_Meta`) Are Reported
- **`V33_Meta` (`96.69 ± 0.19%`):** Adds V3.3 `GateAuxVis` + `DeepOCR` + `Top-3 Avg` on top of `+Meta`. It sets our **highest single-model 5-seed mean (`96.69%`)**, beating Base Paper (`95.50%`) by **`+1.19%`** and becoming **statistically significant over leak-fixed `M0` (`95.97 ± 0.37%`)** (`+0.72%`, `95% CI [+0.03, +1.40]`, `boot p = 0.0408 < 0.05`), cutting mean errors from `80.4` → **`66.0`** (`-17.9%`) and halving missed fake news (`FN`: `48.2` → **`23.4`**).
- **`V32_OCR_LoRA_Meta_Fixed` (`96.56 ± 0.15%`, 5-Seed Ens. `96.99%`):** Cuts seed variance by **`2.5×`** (`0.37%` → `0.15%`) and yields the highest **5-seed probability ensemble (`96.99%`)**, demonstrating how calibration stability improves ensembling even when single-model `V33_Meta` is higher (`+0.13%`).

## Verified Results Table (`5 Seeds`, Weibo `N=1,996`)

| Model (`+2D Hour Meta`) | Protocol | Acc (%) | Macro F1 (%) | Real F1 | Fake F1 | Δ vs Base Paper | Δ vs `M0` (`Boot p`) | 5-Seed Ens.* |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Qian et al. (2026) | `+Timestamp + TestLeak`, `s129` | 95.50 | 95.50 | 95.30 | 95.70 | Ref. | — | — |
| `M0_Meta_Base` | `+Timestamp`, Held-out Val, 5s | 95.97 ± 0.37 | 95.97 ± 0.37 | 95.99 | 95.95 | +0.47% | Ref. (`M0`) | — |
| `V32_Clean_Meta_Fixed` | `V3.2 + Meta`, Held-out Val | 96.13 ± 0.54 | 96.13 ± 0.54 | 96.12 | 96.15 | +0.63% | +0.16% (`p=0.639`) | 96.54% |
| `V32_OCR_Meta_Fixed` | `+OCR + Meta`, Held-out Val | 96.27 ± 0.47 | 96.27 ± 0.47 | 96.22 | 96.32 | +0.77% | +0.30% (`p=0.405`) | 96.34% |
| `V32_OCR_LoRA_Meta_Fixed` | `+OCR + LoRA-KD + Meta` | 96.56 ± 0.15 | 96.56 ± 0.15 | 96.54 | 96.59 | +1.06% | +0.59% (`p=0.089` n.s.) | **96.99%** |
| **`V33_Meta` (Ours Best +Meta)** | **`+GateAux + DeepOCR + Meta`** | **96.69 ± 0.19** | **96.69 ± 0.19** | **96.65** | **96.73** | **+1.19%** | **`+0.72%` (`p=0.041 *`)** | 96.84% |

## Running Code in This Pipeline
```bash
cd code/
python train_unified_cfca_sahn.py \
  --run_name V33_Meta --use_meta --v3_root ../data/weibo/full_v3 --data_root ../data/weibo \
  --roberta_path hfl/chinese-roberta-wwm-ext --tok_max_len 160 \
  --use_ema --use_ocr --ocr_deep --lam_inc_ocr 0.08 --gate_aux_vis \
  --lora_r 4 --lora_lr 1.5e-4 --decoupled_rob --uncertainty_gate --lam_kd 0.20 --topk_ckpt_avg 3 --seed 42
```
