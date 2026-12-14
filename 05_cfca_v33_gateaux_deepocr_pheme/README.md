# 05 — `CFCA-I V3.3` (Best Clean Pipeline): `GateAuxVis` + `DeepOCR` + `GroupVal` + `PHEME JointOCR`

Our flagship zero-leakage multimodal fake news detection pipeline combining **Learned Sigmoid Auxiliary-Vision Gating (`GateAuxVis`)**, **Deep Post-vs-OCR Inconsistency & Residual Contrastive Modeling (`DeepOCR`)**, **Clean Cluster-Disjoint Validation (`GroupVal`)**, and cross-dataset **RapidOCR + Joint RoBERTa Fusion on PHEME (`PHEME_V33_JointOCR`)**.

![Architecture CFCA-I V3.3](visualizations/architecture_cfca_v33.png)
![Weibo Two-Tier Comparison](visualizations/fig1_weibo_two_tier_comparison.png)
![Ablation & PHEME Zero-Overlap](visualizations/fig2_ablation_and_pheme.png)
![5-Seed Stability](visualizations/fig3_per_seed_stability.png)
![Confusion Matrices & Error Reduction](visualizations/fig4_confusion_matrices_and_error_reduction.png)

## V3.3 Innovations Over V3.2
1. **Learned Sigmoid Auxiliary-Vision Gating (`--gate_aux_vis`, Best Clean Mean `91.16%` / `91.98%` Ens.):**
   - Replaces unweighted `Swin-Base` (`68.89%` linear probe) + `ViT-Base` features with learned sigmoid gates initialized near `0.15` (`logit=-1.73`).
   - Outperforms both ungated `V3.2` (`90.93%`) and hard removal `--no_aux_vis` (`90.80%`) on **5/5 seeds** (`[91.43, 91.48, 90.78, 90.98, 91.13]`).
2. **Deep Post-vs-OCR Inconsistency (`inc_ocr_head`) + `z_text` Residual (`--ocr_deep`, Best Event-Disjoint `90.10%`):**
   - Explicitly supervises post-claim vs. in-image OCR text contradictions (`L_inc_ocr`) and injects a gated OCR residual into `z_text` (`L_modal`).
   - Achieves our highest strictly unseen-event generalization on Weibo (`90.10 ± 0.42%`, **`+2.36%`** over `M0a`, **`4/5` Holm sig**).
3. **Clean Event-Clustered Validation (`--group_val` at default `drop=0.3, wd=1e-3`):**
   - Fixes same-event validation leakage cleanly without heavy over-regularization, raising single-seed clean Weibo peak to **`91.83%`** (mean `91.14 ± 0.49%`, **`4/5` Holm sig** vs `M0a`).
4. **PHEME Joint RoBERTa + RapidOCR (`extract_ocr_pheme.py` + `PHEME_V33_JointOCR`):**
   - Extracting OpenAI CLIP ViT-B/16 RapidOCR embeddings (`27.7%` train / `26.9%` test) and retaining RoBERTa in the joint stream (critical because `63%` of PHEME posts are text-only) reaches **`88.35 ± 0.37%` Acc** (`88.85%` 5-seed ensemble, **`+2.72%`** over deduplicated `MFND-DCL`, `p=8.00e-4`, **`4/5` Holm sig**).

## Headline V3.3 Benchmarks (`5 Seeds`, Mean ± Std)

| Dataset / Benchmark | Best Model | Acc (%) | Macro F1 (%) | Real / Fake F1 (%) | 5-Seed Ens. | Error Drop vs Base |
|---|---|---:|---:|---|---:|---:|
| Weibo Clean (`N=1,996`, 0 Meta) | **`V33_GateAuxVis`** | **91.16 ± 0.30** | **91.16 ± 0.30** | 91.23 / 91.09 | **91.98%** | `214.6 -> 176.4` (`-17.8%`) |
| Weibo Clean (`--group_val`) | **`V33_GroupVal`** | **91.14 ± 0.49** | **91.14 ± 0.49** | 91.22 / 91.06 | 91.53% (Peak **91.83%**) | `214.6 -> 176.8` (`-17.6%`) |
| Weibo Event-Disjoint (`N=1,265`) | **`V33_DeepOCR`** | **90.10 ± 0.42** | **90.01** | — | 91.88% (Full) | `+2.36%` vs `M0a` (`4/5` Holm) |
| PHEME 0-Overlap (`N=1,112`) | **`PHEME_V33_JointOCR`** | **88.35 ± 0.37** | **86.80 ± 0.39** | Fake F1 **82.28 ± 0.49** | **88.85%** | `159.8 -> 129.6` (`-18.9%`) |

## Running Code in This Pipeline
```bash
cd code/
# Best Clean Weibo (V33_GateAuxVis)
python train_unified_cfca_sahn.py \
  --run_name V33_GateAuxVis --v3_root ../data/weibo/full_v3 --data_root ../data/weibo \
  --roberta_path hfl/chinese-roberta-wwm-ext --tok_max_len 160 \
  --use_ema --use_ocr --gate_aux_vis --lora_r 4 --lora_lr 1.5e-4 \
  --decoupled_rob --uncertainty_gate --lam_kd 0.20 --seed 42

# Best PHEME Zero-Overlap (PHEME_V33_JointOCR)
python extract_ocr_pheme.py --data_dir ../data/pheme --out_root ../data/pheme/full_v3
python train_pheme_unified.py \
  --run_name PHEME_V33_JointOCR --v3_root ../data/pheme/full_v3 --data_root ../data/pheme \
  --use_ocr --ocr_deep --lam_inc_ocr 0.08 --gate_aux_vis --min_epochs 10 --seed 42

# Evaluate Statistical Significance & Event-Disjoint Subsets
python eval_final_stats.py --weibo_csv ../data/weibo/weibo_test.csv --pheme_labels ../data/pheme/full_v3/test/labels.npy --pred_dir ./predictions
python eval_event_disjoint.py --v3_root ../data/weibo/full_v3 --weibo_csv ../data/weibo/weibo_test.csv --pred_dir ./predictions
```
See `results/FINAL_UNIFIED_RESULTS_REPORT.txt`, `results/COMPARISON_TABLES.md`, and `results/METHODOLOGY.md`.
