# 04 — `CFCA-I V3.2`: In-Image RapidOCR + Decoupled Rank-4 LoRA-KD

Zero-leakage clean multimodal pipeline combining **In-Image RapidOCR Semantic Consistency** (`code/extract_ocr_weibo.py`) with **Decoupled Rank-4 LoRA + Mutual KL Distillation + Uncertainty-Gated Fusion** (`code/unified_cfca_sahn.py`).

![Architecture Overview](visualizations/architecture_cfca_v33.png)
![V3.2 Clean Progression & Event-Disjoint](visualizations/fig_v32_progression_and_disjoint.png)

## Novelty & Implementation Details
1. **In-Image RapidOCR Branch (`--use_ocr`, `lam_ocr=0.35`):**
   - Extracts text embedded inside social media screenshots (`80.2%` Weibo train / `85.0%` Weibo test coverage; URL watermarks filtered).
   - Encodes OCR tokens `[64, 1024]` + CLS in CN-CLIP text space and computes Dual-Max claim-vs-OCR alignment `S_ocr` inside `L_FG`.
2. **Decoupled Rank-4 Q/V LoRA + Mutual KL Distillation (`--lora_r 4 --decoupled_rob --lam_kd 0.20 --uncertainty_gate`):**
   - Full fine-tuning of top RoBERTa layers (`14M` params) memorized training events on 6,778 posts (`-0.62%` drop).
   - Replacing full fine-tuning with Rank-4 Q/V LoRA adapters (`147k` params), mutual KL distillation (`T=2`), and entropy-based gating (`H_clip` vs `H_rob`) eliminated overfitting and boosted generalization.
3. **Strict Zero-Leakage Extractor (`code/extract_full_v3_weibo.py`):**
   - Fixes `VisualTransformer` `NLD->LND` permutation and extracts clean multi-backbone features (`CN-CLIP ViT-H/14`, `Swin-Base`, `ViT-Base`).

## Verified 5-Seed Clean Results (`extra_dim=0`, Zero Leak)

| Model (Clean Tier 1, 5 Seeds) | Full Acc (`N=1,996`) | Macro F1 | Real F1 | Fake F1 | Event-Disjoint (`N=1,265`) | 5-Seed Ens.* |
|---|---:|---:|---:|---:|---:|---:|
| `M0a` Clean Baseline (`MFND-DCL`) | 89.25 ± 0.39 | 89.25 ± 0.39 | 89.37 | 89.12 | 87.75 ± 0.45 | — |
| `V32_Clean_Fixed` (`CFCA-I V3.2`) | 89.83 ± 0.60 | 89.82 ± 0.60 | 90.03 | 89.61 | 88.51 ± 0.74 | 90.43% |
| `V32_LoRA_KD_Fixed` (`+LoRA-KD`) | 90.26 ± 0.42 | 90.26 ± 0.42 | 90.41 | 90.10 | 89.04 ± 0.48 | 90.88% |
| `V32_OCR_Fixed` (`+In-Image OCR`) | 90.60 ± 0.30 | 90.60 ± 0.30 | 90.61 | 90.59 | 89.39 ± 0.28 | 90.93% |
| `V32_OCR_FN_Fixed` (`+OCR + FN-DCL`) | 90.65 ± 0.31 | 90.65 ± 0.31 | 90.68 | 90.62 | 89.42 ± 0.39 | 90.83% |
| **`V32_OCR_LoRA_Fixed` (`V3.2 Best`)** | **90.93 ± 0.27** | **90.93 ± 0.27** | **91.00** | **90.86** | **89.91 ± 0.35** | **91.73%** |

- `M0a -> V32_OCR_LoRA_Fixed`: **`+1.68%`** (`95% CI [+0.71, +2.74]`, bootstrap `p = 6.00e-04`, **`4/5` Holm sig**).
- Per-seed Test Acc: `[91.13%, 91.13%, 90.48%, 90.88%, 91.03%]`.

## Running Code in This Pipeline
```bash
cd code/
python extract_full_v3_weibo.py --raw_dir ../weibo_raw --data_dir ../data/weibo --out_root ../data/weibo/full_v3
python extract_ocr_weibo.py --raw_dir ../weibo_raw --data_dir ../data/weibo --out_root ../data/weibo/full_v3
python train_unified_cfca_sahn.py \
  --run_name V32_OCR_LoRA_Fixed --v3_root ../data/weibo/full_v3 --data_root ../data/weibo \
  --roberta_path hfl/chinese-roberta-wwm-ext --tok_max_len 160 \
  --use_ema --use_ocr --lam_ocr 0.35 --lora_r 4 --lora_lr 1.5e-4 \
  --decoupled_rob --uncertainty_gate --lam_kd 0.20 --seed 42
```
