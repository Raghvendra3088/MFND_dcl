# Base Paper Reproduction & Forensic Audit Results

- **Weibo Test Set (`N=1,996`):**
  - Base Paper Reported (Qian et al., 2026): `95.50% Acc` | `95.30% Real F1` | `95.70% Fake F1` (Macro F1: `95.50%`, seed `129`).
  - `M0` (+Timestamp, Held-out Val, 5 seeds): `95.97 ± 0.37%` (`[95.79, 95.84, 95.74, 96.64, 95.84]`).
  - `M0a` Clean (0 Timestamp, Held-out Val, 5 seeds): `89.25 ± 0.39%` (`[89.33, 89.58, 89.63, 88.98, 88.73]`, Real F1 `89.37%`, Fake F1 `89.12%`).
  - Timestamp Drop: **`-6.72%`** when removing the 2-D cyclical hour feature.
- **PHEME Deduplicated Split (`3,889 / 556 / 1,112`, 0 shared `tweet_id`s):**
  - `PHEME_Clean_MFNDDCL` (5 seeds): `85.63 ± 0.62% Acc` | `79.83 ± 0.59% Fake F1` | `84.34 ± 0.57% Macro F1`.
