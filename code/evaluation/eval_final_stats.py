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

import sys as _sys
from pathlib import Path as _Path
for _sub in ("models", "training", "evaluation"):
    _p = str(_Path(__file__).resolve().parents[1] / _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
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
        ("V32_Clean_Fixed", "preds_V32_Clean_Fixed", False),
        ("V32_OCR_GroupVal", "preds_V32_OCR_GroupVal_Fixed", False),
        ("V32_LoRA_KD_Fixed", "preds_V32_LoRA_KD_Fixed", False),
        ("V32_OCR_Fixed", "preds_V32_OCR_Fixed", False),
        ("V32_OCR_FN_Fixed", "preds_V32_OCR_FN_Fixed", False),
        ("V32_OCR_LoRA_Fixed", "preds_V32_OCR_LoRA_Fixed", False),
        ("V33_NoAuxVis", "preds_V33_NoAuxVis", False),
        ("V33_GateAuxVis", "preds_V33_GateAuxVis", False),
        ("V33_DeepOCR", "preds_V33_DeepOCR", False),
        ("V33_Clean", "preds_V33_Clean", False),
        ("V33_GroupVal", "preds_V33_GroupVal", False),
        ("M0_Meta_Base", "preds_M0", True),
        ("V32_Clean_Meta_Fixed", "preds_V32_Clean_Meta_Fixed", False),
        ("V32_OCR_Meta_Fixed", "preds_V32_OCR_Meta_Fixed", False),
        ("V32_OCR_LoRA_Meta_Fix", "preds_V32_OCR_LoRA_Meta_Fixed", False),
        ("V33_Meta", "preds_V33_Meta", False),
    ]

    print("=== WEIBO 5-SEED SUMMARY (FIXED ZERO-LEAKAGE VISUALS) ===")
    for name, pref, is_con in weibo_models:
        accs, mf1, rf1, ff1 = [], [], [], []
        ok = True
        for s in SEEDS:
            pth = Path(args.pred_dir) / f"{pref}_seed{s}.npy"
            if not pth.exists():
                ok = False
                break
            p = load_preds(args.pred_dir, pref, s, order if is_con else None)
            accs.append(accuracy_score(y_w, p) * 100)
            mf1.append(f1_score(y_w, p, average="macro") * 100)
            per = f1_score(y_w, p, average=None, labels=[0, 1]) * 100
            rf1.append(per[0]); ff1.append(per[1])
        if ok:
            print(f"{name:22s} | Acc={np.mean(accs):5.2f}+/-{np.std(accs,ddof=1):.2f} | MacF1={np.mean(mf1):5.2f}+/-{np.std(mf1,ddof=1):.2f} | RealF1={np.mean(rf1):5.2f} | FakeF1={np.mean(ff1):5.2f}")

    print("\n=== WEIBO 5-SEED PROBABILITY ENSEMBLE (REPORTED SEPARATELY) ===")
    for name, pref in [
        ("V32_Clean_Fixed", "probs_V32_Clean_Fixed"),
        ("V32_LoRA_KD_Fixed", "probs_V32_LoRA_KD_Fixed"),
        ("V32_OCR_Fixed", "probs_V32_OCR_Fixed"),
        ("V32_OCR_FN_Fixed", "probs_V32_OCR_FN_Fixed"),
        ("V32_OCR_LoRA_Fixed", "probs_V32_OCR_LoRA_Fixed"),
        ("V33_NoAuxVis", "probs_V33_NoAuxVis"),
        ("V33_GateAuxVis", "probs_V33_GateAuxVis"),
        ("V33_DeepOCR", "probs_V33_DeepOCR"),
        ("V33_Clean", "probs_V33_Clean"),
        ("V33_GroupVal", "probs_V33_GroupVal"),
        ("V32_Clean_Meta_Fixed", "probs_V32_Clean_Meta_Fixed"),
        ("V32_OCR_Meta_Fixed", "probs_V32_OCR_Meta_Fixed"),
        ("V32_OCR_LoRA_Meta_Fix", "probs_V32_OCR_LoRA_Meta_Fixed"),
        ("V33_Meta", "probs_V33_Meta"),
    ]:
        if all((Path(args.pred_dir) / f"{pref}_seed{s}.npy").exists() for s in SEEDS):
            probs = np.mean([np.load(Path(args.pred_dir) / f"{pref}_seed{s}.npy") for s in SEEDS], axis=0)
            ep = probs.argmax(axis=-1)
            per = f1_score(y_w, ep, average=None, labels=[0, 1]) * 100
            print(f"{name:22s} | EnsAcc={accuracy_score(y_w, ep)*100:5.2f}% | EnsMacF1={f1_score(y_w, ep, average='macro')*100:5.2f}% | RealF1={per[0]:5.2f} | FakeF1={per[1]:5.2f}")

    print("\n=== WEIBO PER-SEED HOLM MCNEMAR & BOOTSTRAP ===")
    pairs = [
        ("M0a_Clean_Base", "preds_M0a", True, "V32_Clean_Fixed", "preds_V32_Clean_Fixed", False),
        ("M0a_Clean_Base", "preds_M0a", True, "V32_OCR_Fixed", "preds_V32_OCR_Fixed", False),
        ("M0a_Clean_Base", "preds_M0a", True, "V32_OCR_LoRA_Fixed", "preds_V32_OCR_LoRA_Fixed", False),
        ("V32_Clean_Fixed", "preds_V32_Clean_Fixed", False, "V32_LoRA_KD_Fixed", "preds_V32_LoRA_KD_Fixed", False),
        ("V32_Clean_Fixed", "preds_V32_Clean_Fixed", False, "V32_OCR_Fixed", "preds_V32_OCR_Fixed", False),
        ("V32_Clean_Fixed", "preds_V32_Clean_Fixed", False, "V32_OCR_LoRA_Fixed", "preds_V32_OCR_LoRA_Fixed", False),
        ("V32_OCR_Fixed", "preds_V32_OCR_Fixed", False, "V32_OCR_LoRA_Fixed", "preds_V32_OCR_LoRA_Fixed", False),
        ("M0a_Clean_Base", "preds_M0a", True, "V33_GateAuxVis", "preds_V33_GateAuxVis", False),
        ("M0a_Clean_Base", "preds_M0a", True, "V33_GroupVal", "preds_V33_GroupVal", False),
        ("V32_OCR_LoRA_Fixed", "preds_V32_OCR_LoRA_Fixed", False, "V33_NoAuxVis", "preds_V33_NoAuxVis", False),
        ("V32_OCR_LoRA_Fixed", "preds_V32_OCR_LoRA_Fixed", False, "V33_GateAuxVis", "preds_V33_GateAuxVis", False),
        ("V32_OCR_LoRA_Fixed", "preds_V32_OCR_LoRA_Fixed", False, "V33_DeepOCR", "preds_V33_DeepOCR", False),
        ("V32_OCR_LoRA_Fixed", "preds_V32_OCR_LoRA_Fixed", False, "V33_GroupVal", "preds_V33_GroupVal", False),
        ("M0_Meta_Base", "preds_M0", True, "V32_Clean_Meta_Fixed", "preds_V32_Clean_Meta_Fixed", False),
        ("M0_Meta_Base", "preds_M0", True, "V32_OCR_Meta_Fixed", "preds_V32_OCR_Meta_Fixed", False),
        ("M0_Meta_Base", "preds_M0", True, "V32_OCR_LoRA_Meta_Fix", "preds_V32_OCR_LoRA_Meta_Fixed", False),
        ("M0_Meta_Base", "preds_M0", True, "V33_Meta", "preds_V33_Meta", False),
        ("V32_Clean_Meta_Fixed", "preds_V32_Clean_Meta_Fixed", False, "V32_OCR_LoRA_Meta_Fix", "preds_V32_OCR_LoRA_Meta_Fixed", False),
        ("V32_OCR_LoRA_Meta_Fix", "preds_V32_OCR_LoRA_Meta_Fixed", False, "V33_Meta", "preds_V33_Meta", False),
    ]
    for la, pa_p, ac, lb, pb_p, bc in pairs:
        if not all((Path(args.pred_dir) / f"{pa_p}_seed{s}.npy").exists() and (Path(args.pred_dir) / f"{pb_p}_seed{s}.npy").exists() for s in SEEDS):
            continue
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
        pheme_models = [
            ("PHEME_Clean_MFNDDCL", "preds_PHEME_Clean_MFNDDCL"),
            ("PHEME_Unified", "preds_PHEME_Unified"),
            ("PHEME_V33_OCR_LoRA", "preds_PHEME_V33_OCR_LoRA"),
            ("PHEME_V33_GateAux_OCR_LoRA", "preds_PHEME_V33_GateAux_OCR_LoRA"),
            ("PHEME_V33_JointOCR", "preds_PHEME_V33_JointOCR"),
        ]
        for name, pref in pheme_models:
            if not all((Path(args.pred_dir) / f"{pref}_seed{s}.npy").exists() for s in SEEDS):
                continue
            accs, mf1, ff1, rf1 = [], [], [], []
            for s in SEEDS:
                p = load_preds(args.pred_dir, pref, s)
                accs.append(accuracy_score(y_p, p) * 100)
                _, _, f1, _ = precision_recall_fscore_support(y_p, p, average=None, labels=[0, 1], zero_division=0)
                rf1.append(f1[0] * 100); ff1.append(f1[1] * 100); mf1.append(np.mean(f1) * 100)
            print(f"{name:26s} | Acc={np.mean(accs):5.2f}+/-{np.std(accs,ddof=1):.2f} | FakeF1={np.mean(ff1):5.2f}+/-{np.std(ff1,ddof=1):.2f} | MacF1={np.mean(mf1):5.2f}+/-{np.std(mf1,ddof=1):.2f}")
        for name, pref in [
            ("PHEME_Unified", "probs_PHEME_Unified"),
            ("PHEME_V33_OCR_LoRA", "probs_PHEME_V33_OCR_LoRA"),
            ("PHEME_V33_GateAux_OCR_LoRA", "probs_PHEME_V33_GateAux_OCR_LoRA"),
            ("PHEME_V33_JointOCR", "probs_PHEME_V33_JointOCR"),
        ]:
            if all((Path(args.pred_dir) / f"{pref}_seed{s}.npy").exists() for s in SEEDS):
                probs = np.mean([np.load(Path(args.pred_dir) / f"{pref}_seed{s}.npy") for s in SEEDS], axis=0)
                ep = probs.argmax(axis=-1)
                per = precision_recall_fscore_support(y_p, ep, average=None, labels=[0, 1], zero_division=0)[2] * 100
                print(f"  [PHEME Ens] {name:24s} | Acc={accuracy_score(y_p, ep)*100:5.2f}% | FakeF1={per[1]:5.2f}% | MacF1={np.mean(per):5.2f}%")
        for base_name, base_pref, tgt_name, tgt_pref in [
            ("PHEME_Clean_MFNDDCL", "preds_PHEME_Clean_MFNDDCL", "PHEME_Unified", "preds_PHEME_Unified"),
            ("PHEME_Clean_MFNDDCL", "preds_PHEME_Clean_MFNDDCL", "PHEME_V33_OCR_LoRA", "preds_PHEME_V33_OCR_LoRA"),
            ("PHEME_Clean_MFNDDCL", "preds_PHEME_Clean_MFNDDCL", "PHEME_V33_GateAux_OCR_LoRA", "preds_PHEME_V33_GateAux_OCR_LoRA"),
            ("PHEME_Clean_MFNDDCL", "preds_PHEME_Clean_MFNDDCL", "PHEME_V33_JointOCR", "preds_PHEME_V33_JointOCR"),
            ("PHEME_Unified", "preds_PHEME_Unified", "PHEME_V33_JointOCR", "preds_PHEME_V33_JointOCR"),
        ]:
            if not all((Path(args.pred_dir) / f"{tgt_pref}_seed{s}.npy").exists() for s in SEEDS):
                continue
            raw_p, pas, pbs = [], [], []
            for s in SEEDS:
                pa = load_preds(args.pred_dir, base_pref, s)
                pb = load_preds(args.pred_dir, tgt_pref, s)
                pas.append(pa); pbs.append(pb)
                pv, _, _ = exact_mcnemar_test(pa, pb, y_p)
                raw_p.append(pv)
            holm_p = holm_bonferroni_correction(raw_p)
            diff, lo, hi, bp = paired_item_bootstrap(pas, pbs, y_p)
            sig = sum(x < 0.05 for x in holm_p)
            print(f"{base_name:19s} -> {tgt_name:24s} | diff={diff:+.2f}% [{lo:+.2f}, {hi:+.2f}] (boot p={bp:.2e}) | Holm sig {sig}/5 (per_seed={[float(f'{x:.2e}') for x in holm_p]})")


if __name__ == "__main__":
    main()
