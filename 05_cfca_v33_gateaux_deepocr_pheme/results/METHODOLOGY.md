# Methodology & Architectural Enhancements Over MFND-DCL

This document details how our **CFCA-I V3.3** framework builds upon, audits, reproduces, and extends **MFND-DCL** (*Multimodal Fake News Detection based on Dual Contrastive Learning*, Qian et al., 2026, *Information Processing & Management* 63, 104812).

---

## 1. Base Paper Reproduction & Forensic Audit Summary

Before modifying the base architecture, we audited the official repository ([chenyujia-max/MFND-DCL](https://github.com/chenyujia-max/MFND-DCL)) and reproduced its behavior under two controlled protocols:

1. **Temporal Shortcut Discovery (`MFND-DCL.py` L192–228, L253; `split_dataset.py` L19–25):**
   - Although Section 3.1 (p. 4) and Section 7 (p. 17) of the paper state the model takes only $(T_i, I_i)$ and does not model temporal dynamics, the released code appends 2-D cyclical hour encodings $[\sin(2\pi h/24), \cos(2\pi h/24)]$ onto both 1024-D text and image vectors (`input_dim = 1026`).
   - Unix-ms timestamps in real news fail `%Y-%m-%d %H:%M` parsing and trigger a `datetime.now().hour` fallback (`hour=14` for `996/996` real test posts vs. `68/1000` fake test posts), yielding **90.48%** test accuracy from the 2-D timestamp alone.
2. **Test-Set Early Stopping (`MFND-DCL.py` L316–345, L444–458):**
   - `val_data` is loaded but omitted from `train_and_evaluate(train_data, test_data, ...)`, leaking `test_loader` into checkpoint selection.
3. **Encoder & Multi-Seed Audit:**
   - Paper text states `CLIP ViT-B/16` (`512-d`) and seed `129`; `split_dataset.py` uses `Chinese-CLIP ViT-H/14` (`1024-d`). We evaluate every variant across **5 fixed seeds `[42, 123, 129, 2024, 3407]`** with held-out validation early stopping.
4. **PHEME Deduplication & Zero-Overlap Split (`code/data_prep/preprocess_pheme.py`):**
   - Legacy cached splits contained `572` test-in-train (`39.4%`) and `82` test-in-val overlapping `tweet_id`s. We construct a strictly disjoint **`3,889 / 556 / 1,112`** split (`0` shared IDs).
5. **`VisualTransformer` `NLD` vs. `LND` Fix (`code/data_prep/extract_full_v3_weibo.py`):**
   - Fixing missing `x.permute(1, 0, 2)` around `cn_clip`'s `VisualTransformer` eliminated cross-image batch mixing inside label-sorted CSV batches (`clip_img_cls std` restored from `1.89e-05` to `0.0240`).

**Protocol Bifurcation:**
- **Tier 1 Clean (`M0a` baseline = `89.25 ± 0.39%`):** Pure text + image (`drop_temporal=True`, `extra_dim=0`), held-out validation, zero batch/test leakage.
- **Tier 2 `+Meta` (`M0` reproduction = `95.97 ± 0.37%`):** Reproduces the base paper's `+2D hour` code feature set (`extra_dim=2`) *without* test-set early stopping or visual batch mixing, directly comparable to Qian et al.'s `95.50%`.

---

## 2. Proposed Novelty Components (`V3.2` → `V3.3`)

### Novelty 1: Claim-Focused Fine-Grained Alignment (`CFCA-I`, `code/models/unified_cfca_sahn.py`)
Whereas base MFND-DCL applies contrastive loss solely to globally pooled post embeddings, `CFCA-I` decomposes text into `L=160` token states and images into `7×7=49` spatial patch tokens (`ViT-H/14` on Weibo, `ViT-B/16` on PHEME):
- **Learned Claim & Region Importance ($a_i, b_j$):** Attention-weighted pooling with masked padding suppression (`-1e4` before softmax) focuses on salient entities/claims and visual regions rather than stopwords or borders.
- **Bidirectional 4-Head Gated Cross-Attention (`MHGatedCrossAttn`):** Computes both text-to-patch ($T \leftarrow I$) and patch-to-text ($I \leftarrow T$) representations modulated by token-wise gates, stabilized with `WordDrop (p=0.1)` and reduced `PatchMask (k=3 / 49, 6%)`.
- **Dual-Max Fine-Grained Contrastive Loss ($\mathcal{L}_{FG}$, `FGLoss`):** Replaces bilinear double-sum pooling (which mathematically collapses to a pooled dot product) with bidirectional Chamfer-like max-alignment:
  $$S_{align}(T, I) = \frac{1}{2}\left(\sum_i a_i \max_j \cos(t_i, v_j) + \sum_j b_j \max_i \cos(t_i, v_j)\right)$$
- **Self-Supervised Cross-Modal Inconsistency Head ($\mathcal{L}_{inc}$):** Trains a bilinear/elementwise comparator (`[T_c, I_c, |T_c - I_c|, T_c * I_c]`) using real posts as positive consistent pairs and cross-shuffled real-post pairs as synthetic inconsistent negatives, preventing fake-news self-contradictions from being treated as positive alignments.

### Novelty 2: In-Image RapidOCR Semantic & Deep Mismatch Modeling (`extract_ocr_*.py`, `--ocr_deep`)
Many real-world rumors on Weibo (`80.2%` train / `85.0%` test OCR coverage) and PHEME (`27.7%` train / `26.9%` test coverage) embed manipulated headlines, chat logs, or stamped notices inside images.
- **Semantic OCR Branch (`--use_ocr`):** Extracts embedded text via RapidOCR (filtering watermarks/URLs), encodes tokens and CLS embeddings in the shared CLIP semantic space, computes claim-vs-OCR Dual-Max similarity `S_ocr` inside $\mathcal{L}_{FG}$, and fuses availability-gated `proj_ocr_c` embeddings.
- **Deep OCR Extension (`--ocr_deep`, `V3.3`):** Adds (i) an explicit Post-vs-OCR inconsistency head `inc_ocr_head(T_claim, O_c)` supervised via $\mathcal{L}_{inc\_ocr}$ on OCR-bearing posts, and (ii) a learnable scaled OCR semantic residual (`ocr_z_scale * proj(ocr_emb)`) directly into `z_text` inside modal contrastive loss $\mathcal{L}_{modal}$, lifting Strict Event-Disjoint generalization (`N=1,265`) to **`90.10 ± 0.42%`** (`+2.36%` over `M0a`).

### Novelty 3: Learned Sigmoid Auxiliary-Vision Gating (`--gate_aux_vis`, `V3.3`)
Linear probing on fixed single-image Weibo caches revealed an alignment imbalance (`clip_img_cls` = `82.46%` vs. unaligned `swin_img_cls` = `68.89%`). Injecting `Swin-Base` and `ViT-Base` CLS vectors at equal `1.0` weight caused overfitting, whereas hard-removing them (`--no_aux_vis`) sacrificed visual diversity (`90.80 ± 0.13%`).
- **Solution (`--gate_aux_vis`):** Modulates auxiliary CLS projections via learnable sigmoid scalars (`aux_swin_gate`, `aux_vit_gate`, initialized to `-1.73` $\Rightarrow \sigma \approx 0.15$). This consistently outperforms both ungated `V3.2` and `--no_aux_vis` across **5/5 seeds**, achieving **`91.16 ± 0.30%`** (`91.98%` 5-seed ensemble).

### Novelty 4: Decoupled Rank-4 LoRA + Mutual KL Distillation & Uncertainty Gate (`Weibo V3.2/V3.3`)
Full/top-layer `Chinese-RoBERTa` fine-tuning (`14M+` parameters) overfits Weibo's `6,778` training events.
- **Solution:** Injects rank-4 trainable `LoRA` adapters (`147k` params on `query`/`value`) into frozen `RoBERTa`, isolates the LoRA+Swin stream (`--decoupled_rob`) so `clf_clip` stays purely aligned, couples predictions with temperature-scaled mutual KL distillation ($\mathcal{L}_{KD}, T=2.0$), and blends `p_joint`, `p_clip`, and `p_rob` using an entropy-based uncertainty gate (`--uncertainty_gate`).
- **Cross-Dataset Modality Lesson (`PHEME_V33_JointOCR`):** Because `63%` of PHEME posts are text-only (`has_img=False`), decoupling RoBERTa weakens `clf_clip` on text-only tweets (`87.01%`). Retaining joint RoBERTa fusion alongside RapidOCR + DeepOCR + GateAuxVis + warmup-protected early stopping (`--min_epochs 10`) pushes PHEME to **`88.35 ± 0.37%`** (`88.85%` ensemble).

### Novelty 5: Bounded Learnable Temperature & Cluster-Disjoint Validation
- Contrastive temperatures ($\tau_s, \tau_m, \tau_{fg}$) are learned end-to-end inside sigmoid-bounded intervals (`[0.05, 0.50]` / `[0.05, 1.0]`) to eliminate `NaN` collapse.
- Cluster-disjoint validation (`--group_val`) at standard regularization (`dropout=0.3, wd=1e-3`) prevents early stopping on validation event spikes (`Ep 5–6`), achieving peak single-seed clean accuracy **`91.83%`** (`91.14 ± 0.49%` mean).

---

## 3. Honest Negative-Result Ablations (Excluded from Headline Claims)
1. **`SAHN-DCL` Ambiguity-Weighted & FN-Masked Contrastive Losses (`sahn_losses.py`):** Added only `+0.05%` (`V32_OCR_Fixed 90.60%` vs. `V32_OCR_FN_Fixed 90.65%`) cleanly and `+0.12%` n.s. on legacy features; not claimed as a performance driver.
2. **Hard Auxiliary Removal (`--no_aux_vis`):** `90.80 ± 0.13%` (lower variance, `-0.13%` mean vs. `V32 Best`; superseded by `--gate_aux_vis` at `91.16%`).
3. **Top-3 Checkpoint Averaging on Random Val (`V33_Clean`):** Averaged early Epoch `5–6` random-val spikes before $\mathcal{L}_{FG}$ ramp finished (`90.81 ± 0.33%`).
4. **Decoupled RoBERTa on Text-Dominant PHEME (`PHEME_V33_OCR_LoRA`):** `86.89%–87.01%` vs. **`88.35%`** for joint `PHEME_V33_JointOCR`.
