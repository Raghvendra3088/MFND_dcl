# CFCA-I V1 & V2 Historical Evolution & `NLD -> LND` Audit

| Configuration | Visual Cache Status | Temporal Meta? | Accuracy (%) | Status |
|---|---|---:|---:|---|
| `M0a` Clean Baseline (Verified) | Fixed single-image | No | **89.25 ± 0.39** | Valid Reference |
| `V32_Clean_Fixed` (CFCA-I on fixed visuals) | **Fixed `LND`** | No | **89.83 ± 0.60** | Valid Zero-Leakage |
| Pre-Fix `M5a` (V1 Token-Patch) | Pre-fix `NLD` (leaky) | No | `92.07 ± 0.54` | Deprecated Legacy |
| Pre-Fix `E4v2` (V2 Enhanced) | Pre-fix `NLD` (leaky) | No | `94.27 ± 0.43` | Deprecated Legacy |
| Pre-Fix `M2–M5` (`M4` = `93.33%`) | Pre-fix `NLD` + `extra_dim=2` | Yes | `91.79–93.33` | Deprecated Legacy |
