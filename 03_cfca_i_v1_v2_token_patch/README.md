# 03 — `CFCA-I` V1 & V2 Token-Patch Pipelines (+ `NLD -> LND` Visual Audit)

Implements token-level text and `7×7=49` spatial patch **Claim-Focused Cross-Modal Alignment (`CFCA-I V1` / `V2`)** (`code/cfca_modules.py`, `code/cfca_enhanced_v2_modules.py`, `code/extract_tokens_cnclip.py`) and documents the `NLD -> LND` `VisualTransformer` bug audit.

![CFCA-I V1/V2 & NLD->LND Audit](visualizations/fig_v1_v2_dualmax_audit.png)

## Key Architectural Innovations
1. **Claim & Region Importance Heads (`a_i, b_j`):** Attention-weighted pooling with masked padding (`-1e4` before softmax) suppresses padding tokens and irrelevant background patches.
2. **Bidirectional 4-Head Gated Cross-Attention:** Extends pooled GCA to fine-grained `L=64` token ↔ `49` spatial patch interactions.
3. **Mathematical Correction (`Dual-Max L_FG`):** Bilinear sum alignment $\sum_{i,j} a_i b_j \cos(t_i, h_j)$ mathematically collapses into a single pooled dot product; `FGLoss` replaces it with bidirectional Chamfer-like max alignment:
   $$S_{align}(T, I) = \frac{1}{2}\left(\sum_i a_i \max_j \cos(t_i, h_j) + \sum_j b_j \max_i \cos(t_i, h_j)\right)$$
4. **V2 Generalization Fixes (`cfca_enhanced_v2_modules.py`):** Reduced `patch_mask_k: 7 -> 3`, replaced `BatchNorm1d` with `LayerNorm`, added `CosineAnnealingLR`, and increased budget (`30` epochs, `patience=15`).

## Critical Forensic Audit (`VisualTransformer` `NLD -> LND` Bug)
- Early cached features passed `[B, Seq, D]` (`NLD`) directly into `cn_clip`'s `VisualTransformer`, which expects `[Seq, B, D]` (`LND`).
- In label-sorted Weibo CSV batches (`label switches = 1`), cross-image attention leakage collapsed `clip_img_cls` variance to `std = 1.89e-05` and inflated pre-fix legacy runs (`M4 93.33%`, `E4 93.13%`, `E4v2 94.27%`).
- Adding `x = x.permute(1, 0, 2)` in `code/extract_tokens_cnclip.py` restored true single-image feature variance (`std = 0.0240`, `1,270×` higher, paired cosine `0.2273` vs `0.1389` unpaired). Legacy pre-fix numbers are therefore retained here strictly for historical audit transparency and **excluded** from V3.2/V3.3 headline comparisons.

## Running Code in This Pipeline
```bash
cd code/
python extract_tokens_cnclip.py --data_dir ../data/weibo --out_dir ../data/weibo/tokens
python train_cfcai.py --config M5a --drop_temporal
python train_cfca_enhanced_v2.py --config E4
```
See `results/CFCA_V1_V2_EVOLUTION.md`.
