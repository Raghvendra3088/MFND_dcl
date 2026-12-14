# CFCA-I V3.2 (OCR + LoRA-KD) Verified Results (`N=1,996` / `N=1,265` Disjoint)

| Comparison (`N=1,996/seed`) | Mean Diff [95% Boot CI] | Boot p | Holm Sig |
|---|---:|---:|---|
| `M0a Clean` → `V32_Clean_Fixed` | `+0.58% [-0.42, +1.62]` | `2.52e-01` | `0 / 5` |
| `M0a Clean` → `V32_OCR_Fixed` | `+1.35% [+0.36, +2.40]` | `5.80e-03` | `2 / 5` |
| `M0a Clean` → `V32_OCR_LoRA_Fixed` | **`+1.68% [+0.71, +2.74]`** | **`6.00e-04`** | **`4 / 5`** |
| `V32_Clean_Fixed` → `V32_LoRA_KD_Fixed` | `+0.43% [+0.03, +0.84]` | `3.70e-02` | `1 / 5` |
| `V32_Clean_Fixed` → `V32_OCR_Fixed` | `+0.77% [+0.23, +1.31]` | `6.00e-03` | `1 / 5` |
| `V32_Clean_Fixed` → `V32_OCR_LoRA_Fixed` | `+1.10% [+0.58, +1.63]` | `0.00e+00` | `1 / 5` |
