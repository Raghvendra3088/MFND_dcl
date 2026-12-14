# SAHN-DCL Experimental Results Summary

- Pooled-feature `SAHN-DCL` (`E1–E5`) on CN-CLIP features gives `96.14%–96.45%` vs `M0` `96.45 ± 0.20%` (`p = 0.058–1.00`, not significant).
- Standalone `SAHN E6` (`89.87 ± 0.89%`) and `V32_NoSAHN` (`95.46 ± 0.46%` vs `95.58%`, Δ = `-0.12%` n.s.) confirm hard-negative mining does not beat well-separated CLIP contrastive embeddings.
- Bounded learnable temperature clamping (`tau in [0.05, 0.50]`) eliminated all `NaN` instabilities observed in unclamped `SupConLoss`/`MultimodalConsistencyLoss` runs and is retained cleanly in `04_ocr_lora_kd_v32` and `05_cfca_v33_gateaux_deepocr_pheme`.
