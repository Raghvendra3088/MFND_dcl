# 02 — `SAHN-DCL`: Semantic-Ambiguity-Aware Hard-Negative Dual Contrastive Learning

Implements and evaluates **SAHN-DCL** (`code/sahn_losses.py`, `code/train_sahn.py`), testing bounded hard-negative weighting, false-negative overlap masking, and learnable clamped temperature $\tau \in [0.05, 1.0]$ on top of MFND-DCL.

![SAHN-DCL Ablation Ladder](visualizations/fig_sahn_ablation.png)

## Architecture & Methodology
1. **Valid-Negative Overlap Masking ($M_{modal}$):** Masks off-diagonal candidates whose text cosine similarity exceeds $\theta_{overlap}=0.85$ so near-duplicate claims are not penalized as false negatives.
2. **Semantic Ambiguity Proxy ($A_{ij} \in [0, 1]$):** Computes $A_{ij} = 1 - |2\sigma((s_{ij} - s_{mean})/\sigma_s) - 1|$ to avoid over-penalizing boundary pairs.
3. **Bounded Weighting ($W_{ij} \in [1, 1+\alpha]$) & Clamped Temperature ($\tau \in [0.05, 0.50]$):** Prevents `log(W_ij)` / temperature divergence that previously caused `NaN` losses.

## Verified Results & Honest Negative Finding

| Config (`+Meta` Code Protocol, 5 Seeds) | Sample SAHN | Modal SAHN | Ambiguity Proxy | Accuracy (%) | Macro F1 (%) | Δ vs `M0` / Significance |
|---|---:|---:|---:|---:|---:|---|
| `M0` (MFND-DCL +Meta Ref) | — | — | — | 96.45 ± 0.20 | 96.45 ± 0.20 | Reference |
| `E1` (Neg Masking Only, $\alpha=0$) | — | — | — | 96.45 ± 0.20 | 96.45 ± 0.20 | ±0.00% (`p=1.00`, n.s.) |
| `E2` (+Sample SAHN, $\alpha_s=1.0$) | Yes | — | — | 96.43 ± 0.30 | 96.43 ± 0.30 | -0.02% (`p=0.946`, n.s.) |
| `E3` (+Modal SAHN, $\alpha_m=0.8$) | — | Yes | — | 96.45 ± 0.30 | 96.45 ± 0.30 | ±0.00% (`p=0.947`, n.s.) |
| `E4` (Combined SAHN, $\beta=0$) | Yes | Yes | — | 96.29 ± 0.28 | 96.29 ± 0.28 | -0.16% (`p=0.316`, n.s.) |
| `E5` (+Ambiguity Proxy, $\beta=0.5$) | Yes | Yes | Yes | 96.14 ± 0.62 | 96.14 ± 0.62 | -0.31% (`p=0.058`, n.s.) |
| `E6` (Token CFCA-I + SAHN) | Yes | Yes | Yes | 89.87 ± 0.89 | 89.86 ± 0.91 | -6.58% (`p<0.001`) |
| **Abation inside V3.2 (`NoSAHN` vs `Full`)** | — | — | — | **95.46 ± 0.46** vs 95.58 ± 0.35 | — | **-0.12% (`n.s.`)** |

**Why this matters:** On already well-separated 1024-D CN-CLIP features, hard-negative reweighting produces **no significant improvement** (`p = 0.316`, n.s.) and is **excluded from headline novelty claims**. What *did* transfer cleanly into **V3.2/V3.3** are **strict temperature clamping (`[0.05, 0.50]`)** (stopping NaNs) and **False-Negative masking (`sahn_losses.py`)**.

## Running Code in This Pipeline
```bash
cd code/
python train_sahn.py --exp_name E4 --use_sahn_sample --use_sahn_modal
python eval_sahn.py
```
See `results/SAHN_DCL_MATH.txt` and `results/SAHN_DCL_RESULTS.md`.
