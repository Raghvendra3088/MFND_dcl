# Tier 2 `+2D Cyclical Hour Meta` Verified Results

- `V33_Meta` 5-Seed Acc: `[96.84%, 96.54%, 96.49%, 96.94%, 96.64%]` → **`96.69 ± 0.19%`** (Ens: `96.84%`).
- `V32_OCR_LoRA_Meta_Fixed` 5-Seed Acc: `[96.79%, 96.44%, 96.49%, 96.44%, 96.64%]` → **`96.56 ± 0.15%`** (Ens: **`96.99%`**).
- Significance (`M0 -> V33_Meta`, 10,000 paired bootstrap resamples): **`+0.72% [95% CI: +0.03%, +1.40%]`**, **`p = 4.08e-02 < 0.05`**.
- 5-Seed Mean Confusion Matrix (`M0` → `V33_Meta` on `N=1,996`): Errors `80.4 -> 66.0` (`-17.9%`); `TN=953.4`, `FP=42.6`, `FN=23.4` (halved from `48.2`), `TP=976.6`.
