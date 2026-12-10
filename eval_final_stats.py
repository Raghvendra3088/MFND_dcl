"""
eval_final_stats.py
===================
Computes verified 5-seed metrics (mean +/- ddof=1 sample std), per-seed exact
two-sided McNemar tests with Holm-Bonferroni correction across the 5 seeds,
and 10,000-resample item-level paired bootstrap confidence intervals using stats.py.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from stats import exact_mcnemar_test, holm_bonferroni_correction

SEEDS = [42, 123, 129, 2024, 3407]


def paired_item_bootstrap(pa_list, pb_list, y, n_resamples=10000, seed=42):
    ca = np.mean([(p == y).astype(np.float64) for p in pa_list], axis=0)
    cb = np.mean([(p == y).astype(np.float64) for p in pb_list], axis=0)
    diff_per_item = cb - ca
    rng = np.random.RandomState(seed)
    n = len(y)
    boots = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        boots[k] = diff_per_item[idx].mean() * 100.0
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    p_val = min(1.0, 2.0 * min(np.mean(boots <= 0), np.mean(boots >= 0)))
    return float(diff_per_item.mean() * 100.0), float(ci_lo), float(ci_hi), float(p_val)


def load_preds(pred_dir, prefix, seed, order=None):
    arr = np.load(Path(pred_dir) / f"{prefix}_seed{seed}.npy")
    if order is None:
        return arr
    out = np.empty_like(arr)
    out[order] = arr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weibo_csv", default="./data/weibo/weibo_test.csv")
    ap.add_argument("--pheme_labels", default="./data/pheme/full_v3/test/labels.npy")
    ap.add_argument("--pred_dir", default="./predictions")
    args = ap.parse_args()

    df_w = pd.read_csv(args.weibo_csv)
    y_w = df_w["label"].values
    order = np.argsort(df_w["post_id"].astype(str).values, kind="stable")

    weibo_models = [
        ("M0a_Clean_Base", "preds_M0a", True),
        ("E0v2_Clean", "preds_v2_E0v2", False),
        ("M5a_CFCAI_V1", "preds_M5a", False),
        ("E4v2_Enhanced_V2", "preds_v2_E4v2", False),
        ("Unified_NoInc", "preds_Unified_V32_NoInc", False),
        ("Unified_NoFG", "preds_Unified_V32_NoFG", False),
        ("Unified_Best_Clean", "preds_Unified_V32_NoRoBERTa", False),
        ("M0_Meta_Base", "preds_M0", True),
        ("Unified_Best_Meta", "preds_Unified_V32_Best_Meta", False),
        ("Unified_Meta_Rob", "preds_Unified_V32_Meta", False),
    ]

    print("=== WEIBO 5-SEED SUMMARY ===")
    for name, pref, is_con in weibo_models:
        accs, mf1, rf1, ff1 = [], [], [], []
        for s in SEEDS:
            p = load_preds(args.pred_dir, pref, s, order if is_con else None)
            accs.append(accuracy_score(y_w, p) * 100)
            mf1.append(f1_score(y_w, p, average="macro") * 100)
            per = f1_score(y_w, p, average=None, labels=[0, 1]) * 100
            rf1.append(per[0]); ff1.append(per[1])
        print(f"{name:20s} | Acc={np.mean(accs):5.2f}+/-{np.std(accs,ddof=1):.2f} | MacF1={np.mean(mf1):5.2f}+/-{np.std(mf1,ddof=1):.2f} | RealF1={np.mean(rf1):5.2f} | FakeF1={np.mean(ff1):5.2f}")

    print("\n=== WEIBO PER-SEED HOLM MCNEMAR & BOOTSTRAP ===")
    pairs = [
        ("M0a_Clean_Base", "preds_M0a", True, "Unified_Best_Clean", "preds_Unified_V32_NoRoBERTa", False),
        ("M5a_CFCAI_V1", "preds_M5a", False, "Unified_Best_Clean", "preds_Unified_V32_NoRoBERTa", False),
        ("E0v2_Clean", "preds_v2_E0v2", False, "Unified_Best_Clean", "preds_Unified_V32_NoRoBERTa", False),
        ("E4v2_Enhanced_V2", "preds_v2_E4v2", False, "Unified_Best_Clean", "preds_Unified_V32_NoRoBERTa", False),
        ("Unified_NoInc", "preds_Unified_V32_NoInc", False, "Unified_Best_Clean", "preds_Unified_V32_NoRoBERTa", False),
        ("Unified_NoFG", "preds_Unified_V32_NoFG", False, "Unified_Best_Clean", "preds_Unified_V32_NoRoBERTa", False),
        ("M0_Meta_Base", "preds_M0", True, "Unified_Meta_Rob", "preds_Unified_V32_Meta", False),
    ]
    for la, pa_p, ac, lb, pb_p, bc in pairs:
        raw_p, pas, pbs = [], [], []
        for s in SEEDS:
            pa = load_preds(args.pred_dir, pa_p, s, order if ac else None)
            pb = load_preds(args.pred_dir, pb_p, s, order if bc else None)
            pas.append(pa); pbs.append(pb)
            pv, _, _ = exact_mcnemar_test(pa, pb, y_w)
            raw_p.append(pv)
        holm_p = holm_bonferroni_correction(raw_p)
        diff, lo, hi, bp = paired_item_bootstrap(pas, pbs, y_w)
        sig = sum(x < 0.05 for x in holm_p)
        print(f"{la:18s} -> {lb:18s} | diff={diff:+.2f}% [{lo:+.2f}, {hi:+.2f}] (boot p={bp:.2e}) | Holm sig {sig}/5 (max={max(holm_p):.2e})")

    if Path(args.pheme_labels).exists():
        y_p = np.load(args.pheme_labels)
        print("\n=== PHEME 5-SEED SUMMARY & PER-SEED HOLM MCNEMAR ===")
        for name, pref in [("PHEME_Clean_MFNDDCL", "preds_PHEME_Clean_MFNDDCL"), ("PHEME_Unified", "preds_PHEME_Unified")]:
            accs, mf1, ff1, rf1 = [], [], [], []
            for s in SEEDS:
                p = load_preds(args.pred_dir, pref, s)
                accs.append(accuracy_score(y_p, p) * 100)
                _, _, f1, _ = precision_recall_fscore_support(y_p, p, average=None, labels=[0, 1], zero_division=0)
                rf1.append(f1[0] * 100); ff1.append(f1[1] * 100); mf1.append(np.mean(f1) * 100)
            print(f"{name:20s} | Acc={np.mean(accs):5.2f}+/-{np.std(accs,ddof=1):.2f} | FakeF1={np.mean(ff1):5.2f}+/-{np.std(ff1,ddof=1):.2f} | MacF1={np.mean(mf1):5.2f}+/-{np.std(mf1,ddof=1):.2f}")
        raw_p, pas, pbs = [], [], []
        for s in SEEDS:
            pa = load_preds(args.pred_dir, "preds_PHEME_Clean_MFNDDCL", s)
            pb = load_preds(args.pred_dir, "preds_PHEME_Unified", s)
            pas.append(pa); pbs.append(pb)
            pv, _, _ = exact_mcnemar_test(pa, pb, y_p)
            raw_p.append(pv)
        holm_p = holm_bonferroni_correction(raw_p)
        diff, lo, hi, bp = paired_item_bootstrap(pas, pbs, y_p)
        sig = sum(x < 0.05 for x in holm_p)
        print(f"PHEME_Clean_MFNDDCL -> PHEME_Unified | diff={diff:+.2f}% [{lo:+.2f}, {hi:+.2f}] (boot p={bp:.2e}) | Holm sig {sig}/5 (per_seed={[float(f'{x:.2e}') for x in holm_p]})")


if __name__ == "__main__":
    main()
