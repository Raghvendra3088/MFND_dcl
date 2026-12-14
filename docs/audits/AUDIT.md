# Forensic Audit: Base Paper (`MFND-DCL`) & Benchmark Integrity

This document summarizes our verified code-level findings comparing our clean protocol against the base paper repository ([chenyujia-max/MFND-DCL](https://github.com/chenyujia-max/MFND-DCL)).

## 1. Weibo Audit Findings (`MFND-DCL.py` & `split_dataset.py`)

1. **Temporal Shortcut Injection (`MFND-DCL.py` lines 192–197, 221–228, 253):**
   - `get_cyclical_time_features(timestamp)` encodes `[sin(2*pi*hour/24), cos(2*pi*hour/24)]` and concatenates these 2 metadata scalars onto *both* 1024-d text and image embeddings (`input_dim = 1026`).
   - In `split_dataset.py` (lines 19–25), `parse_weibo_time` tries `'%Y-%m-%d %H:%M'` and falls back to `datetime.now()` on exception. Because real-news files (`train_nonrumor.txt` / `test_nonrumor.txt`) store Unix-ms timestamps that fail `%Y-%m-%d %H:%M` parsing, 100% of real test tweets (`996/996`) receive the identical fallback `datetime.now()` hour compared to `6.8%` (`68/1000`) of fake tweets. A 2-D timestamp-only probe achieves **90.48%** test accuracy without reading any text or image.
2. **Test Set Early-Stopping Leakage (`MFND-DCL.py` lines 316–345, 444–458):**
   - `main()` loads `val_data` from `weibo_rumor_clip_features.pkl` (line 447), never passes `val_data` to `train_and_evaluate(train_data, test_data, ...)` (line 458), and performs epoch-by-epoch early stopping directly on `test_loader` (`lines 316–345`).
3. **Paper Text vs. Released Code Backbone Mismatch:**
   - The paper text specifies CLIP ViT-B/16 (512-d), whereas `split_dataset.py` (line 16) loads `Chinese-CLIP ViT-H-14` (`1024-d`, giving `input_dim = 1026`).
4. **Single-Seed Evaluation:**
   - `MFND-DCL.py` (lines 17–19) evaluates a single seed (`129`) with no variance reporting.

## 2. PHEME Split Audit Findings

1. **Split Overlap in Legacy `data/pheme/features/{train,val,test}`:**
   - Auditing the legacy `4,300 / 735 / 1,451` (`6,486` `.pt` files) cache revealed **572 test-in-train (`39.4%`)**, **82 test-in-val**, and **275 train-in-val** duplicate `tweet_id`s across `5,557` unique tweets.
2. **Zero-Overlap Split (`pheme_train/val/test.csv`: `3,889 / 556 / 1,112`):**
   - After enforcing zero train/val/test `tweet_id` overlap (`0` shared IDs across all splits), clean 5-seed `MFND-DCL` achieves **85.63% ± 0.62% Accuracy** (`Fake F1: 79.83% ± 0.59%`, `Macro F1: 84.34% ± 0.57%`).

## 3. Feature Extraction Audit (`VisualTransformer` Layout Bug Fixed)

1. **`NLD` vs. `LND` Permutation in `extract_full_v3_weibo.py` & `extract_tokens_cnclip.py`:**
   - Auditing cross-split image similarity exposed that `clip_img_cls.npy` in the initial `full_v3` cache had collapsed (`std = 1.89e-05`, identical across samples) because `v.transformer(x)` in `cn_clip` expects `[Seq, B, Dim]` (`LND`), whereas `[B, Seq, Dim]` (`NLD`) was passed without `x.permute(1, 0, 2)`.
   - Because `weibo_train.csv` and `weibo_test.csv` are label-sorted (`label switches = 1`), `v.transformer` mixed patch representations across contiguous same-label images within each extraction batch, artificially inflating earlier legacy runs (e.g., `95.58%` clean / `98.24%` +meta).
   - Adding `x = x.permute(1, 0, 2)` before and after `v.transformer(x)` restored true visual diversity (`clip_img_cls std = 0.0240`, paired image-text cosine `0.2273` vs. `0.1389` unpaired) and verified `PHEME` (`extract_pheme_v3.py`, HF `CLIPModel`) was unaffected.

## 4. Clean Protocol Enforcement

- `configs/clean.yaml` and `train_unified_cfca_sahn.py` enforce `drop_temporal = True`, `extra_dim = 0`, and runtime assertions verifying `meta is None`.
- All model selection uses a held-out validation split only (`test` evaluated once at the end).
- All comparisons report 5-seed mean ± sample std (`ddof=1`) with per-seed exact two-sided McNemar tests (Holm-Bonferroni adjusted across seeds), 10,000-resample paired item-level bootstrap confidence intervals (`eval_final_stats.py`), and strict cross-split event-disjoint evaluation (`eval_event_disjoint.py`).
