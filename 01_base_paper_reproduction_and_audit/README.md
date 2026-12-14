# 01 — Base Paper Reproduction & Forensic Audit (`MFND-DCL`)

Reproduces **MFND-DCL** (*Multimodal Fake News Detection based on Dual Contrastive Learning*, Qian et al., 2026, *Information Processing & Management* 63, 104812; [chenyujia-max/MFND-DCL](https://github.com/chenyujia-max/MFND-DCL)) under strictly controlled protocols, isolating its temporal shortcut, test-set early-stopping leakage, backbone mismatch, and PHEME cache overlap.

![Stage 0 Audit](visualizations/fig_audit_temporal_and_leakage.png)

## Audit Findings
1. **Undisclosed 2-D Temporal Shortcut (`MFND-DCL.py` L192–228, L253; `split_dataset.py` L19–25):**
   - Although Section 3.1 & Section 7 of the paper define inputs solely as `(Text, Image)` without temporal dynamics, the official code concatenates `[sin(2πh/24), cos(2πh/24)]` onto both 1024-D CLIP vectors (`input_dim = 1026`).
   - Real-news Unix-ms timestamps fail `%Y-%m-%d %H:%M` parsing and fall back to `datetime.now().hour=14` for **996/996 (100%)** real test posts vs. **68/1000 (6.8%)** fake test posts.
   - A standalone classifier on the 2-D timestamp alone hits **90.48%** test accuracy without reading text or images.
2. **Test-Set Early Stopping Leakage (`MFND-DCL.py` L316–345, L444–458):**
   - `val_data` is loaded from pickle but never passed to `train_and_evaluate(train_data, test_data, ...)`; checkpoint selection monitors `test_loader` directly.
3. **Encoder & Seed Mismatch (`split_dataset.py` L16; `MFND-DCL.py` L17–19):**
   - Paper text specifies `CLIP ViT-B/16` (`512-d`) and seed `129`, whereas the code extracts `Chinese-CLIP ViT-H/14` (`1024-d`).
4. **PHEME Legacy Cache Overlap (`preprocess_pheme.py`):**
   - Legacy `features/{train,val,test}` splits contain **572 test-in-train (`39.4%`)** and **82 test-in-val** duplicate `tweet_id`s. Enforcing zero overlap yields a clean `3,889 / 556 / 1,112` split (`0` shared IDs).

## Verified Reproduction Results (5 Seeds `[42, 123, 129, 2024, 3407]`)

| Model / Protocol | Dataset | Timestamp Meta? | Checkpoint Selection | Acc (%) | Macro F1 (%) |
|---|---|---:|---|---:|---:|
| Qian et al. (2026) Reported | Weibo | Yes (implicit in code) | Test set (leaky) | 95.50 | 95.50 |
| `M0` Reproduction (Ours) | Weibo | Yes (`extra_dim=2`) | Held-out Val | **95.97 ± 0.37** | **95.97 ± 0.37** |
| **2-D Timestamp Probe Only** | Weibo | Yes (`2-D` only) | Held-out Val | **90.48** | — |
| **`M0a` Clean Baseline (`MFND-DCL`)** | Weibo | **No (`extra_dim=0`)** | Held-out Val | **89.25 ± 0.39** | **89.25 ± 0.39** |
| Base Paper (`Table 4/5`, overlap cache) | PHEME | No | Unverified overlap | 90.10 / 90.08 | 89.03 |
| **`PHEME_Clean_MFNDDCL` (0-Overlap)** | PHEME | **No** | Held-out Val | **85.63 ± 0.62** | **84.34 ± 0.57** |

## Running Code in This Pipeline
```bash
cd code/
python run_stage0_audit.py
python phase0_runner.py
```
See `results/AUDIT.md` and `results/base_reproduction_results.md` for line-by-line citations.
