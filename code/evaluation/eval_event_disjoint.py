"""
eval_event_disjoint.py
======================
Priority 5: Cross-Split Near-Duplicate / Event-Disjoint Evaluation on Weibo.
Computes maximum cosine similarity between every Weibo test sample (N=1,996) and
all Weibo train samples (N=7,531) in normalized CN-CLIP text and image spaces,
partitions test into Strict Event-Disjoint vs Near-Duplicate subsets, and
evaluates 5-seed Mean +/- Std (ddof=1) + per-seed Holm McNemar from saved .npy predictions.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

import sys as _sys
from pathlib import Path as _Path
for _sub in ("models", "training", "evaluation"):
    _p = str(_Path(__file__).resolve().parents[1] / _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
from stats import exact_mcnemar_test, holm_bonferroni_correction

SEEDS = [42, 123, 129, 2024, 3407]


def load_preds(pred_dir: Path, name: str, order=None):
    arr = []
    for s in SEEDS:
        p = pred_dir / f"preds_{name}_seed{s}.npy"
        if not p.exists():
            return None
        raw = np.load(p)
        if order is not None:
            out = np.empty_like(raw)
            out[order] = raw
            raw = out
        arr.append(raw)
    return arr


def eval_subset(preds_list, labels, mask, name):
    if mask.sum() == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    accs, f1s = [], []
    y = labels[mask]
    for p in preds_list:
        pm = p[mask]
        accs.append(accuracy_score(y, pm) * 100.0)
        f1s.append(f1_score(y, pm, average="macro", zero_division=0) * 100.0)
    return (
        float(np.mean(accs)), float(np.std(accs, ddof=1)),
        float(np.mean(f1s)), float(np.std(f1s, ddof=1)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3_root", default="../data/weibo/full_v3")
    ap.add_argument("--weibo_csv", default="../data/weibo/weibo_test.csv")
    ap.add_argument("--pred_dir", default="./predictions")
    ap.add_argument("--text_thresh", type=float, default=0.85)
    ap.add_argument("--img_thresh", type=float, default=0.90)
    args = ap.parse_args()

    df_w = pd.read_csv(args.weibo_csv)
    order = np.argsort(df_w["post_id"].astype(str).values, kind="stable")

    v3 = Path(args.v3_root)
    tr_t = F.normalize(torch.from_numpy(np.array(np.lib.format.open_memmap(v3 / "train/clip_text_cls.npy", mode="r"))).float(), dim=-1)
    te_t = F.normalize(torch.from_numpy(np.array(np.lib.format.open_memmap(v3 / "test/clip_text_cls.npy", mode="r"))).float(), dim=-1)
    tr_i = F.normalize(torch.from_numpy(np.array(np.lib.format.open_memmap(v3 / "train/clip_img_cls.npy", mode="r"))).float(), dim=-1)
    te_i = F.normalize(torch.from_numpy(np.array(np.lib.format.open_memmap(v3 / "test/clip_img_cls.npy", mode="r"))).float(), dim=-1)
    labels = np.load(v3 / "test/labels.npy")

    max_sim_t = (te_t @ tr_t.T).max(dim=1).values.numpy()
    max_sim_i = (te_i @ tr_i.T).max(dim=1).values.numpy()

    disjoint_mask = (max_sim_t < args.text_thresh) & (max_sim_i < args.img_thresh)
    overlap_mask = ~disjoint_mask

    print(f"=== WEIBO CROSS-SPLIT SIMILARITY AUDIT (N_test={len(labels)}) ===")
    print(f"  Text cos >= {args.text_thresh:.2f} : {(max_sim_t >= args.text_thresh).sum()} / {len(labels)} ({(max_sim_t >= args.text_thresh).mean()*100:.1f}%)")
    print(f"  Img  cos >= {args.img_thresh:.2f} : {(max_sim_i >= args.img_thresh).sum()} / {len(labels)} ({(max_sim_i >= args.img_thresh).mean()*100:.1f}%)")
    print(f"  Strict Event-Disjoint (both below) : {disjoint_mask.sum()} / {len(labels)} ({disjoint_mask.mean()*100:.1f}%)")
    print(f"  Near-Duplicate / Same-Event Overlap: {overlap_mask.sum()} / {len(labels)} ({overlap_mask.mean()*100:.1f}%)")

    pred_dir = Path(args.pred_dir)
    candidates = [
        ("M0a_Clean_Base", "M0a", True),
        ("V32_Clean_Fixed", "V32_Clean_Fixed", False),
        ("V32_LoRA_KD_Fixed", "V32_LoRA_KD_Fixed", False),
        ("V32_OCR_GroupVal_Fixed", "V32_OCR_GroupVal_Fixed", False),
        ("V32_OCR_Fixed", "V32_OCR_Fixed", False),
        ("V32_OCR_FN_Fixed", "V32_OCR_FN_Fixed", False),
        ("V32_OCR_LoRA_Fixed", "V32_OCR_LoRA_Fixed", False),
        ("V33_NoAuxVis", "V33_NoAuxVis", False),
        ("V33_GateAuxVis", "V33_GateAuxVis", False),
        ("V33_DeepOCR", "V33_DeepOCR", False),
        ("V33_Clean", "V33_Clean", False),
        ("V33_GroupVal", "V33_GroupVal", False),
    ]

    print("\n=== PERFORMANCE ON STRICT EVENT-DISJOINT VS NEAR-DUPLICATE SUBSETS ===")
    loaded = {}
    for label, prefix, is_con in candidates:
        p = load_preds(pred_dir, prefix, order if is_con else None)
        if p is None:
            continue
        loaded[label] = p
        fa, fs, ff, ffs = eval_subset(p, labels, np.ones(len(labels), dtype=bool), label)
        da, ds, df, dfs = eval_subset(p, labels, disjoint_mask, label)
        oa, os_, of, ofs = eval_subset(p, labels, overlap_mask, label)
        print(f"{label:24s} | Full={fa:.2f}+/-{fs:.2f} | Disjoint(N={disjoint_mask.sum()})={da:.2f}+/-{ds:.2f} (MacF1={df:.2f}) | Overlap(N={overlap_mask.sum()})={oa:.2f}+/-{os_:.2f}")

    if "M0a_Clean_Base" in loaded and disjoint_mask.sum() > 0:
        base = loaded["M0a_Clean_Base"]
        y_disj = labels[disjoint_mask]
        print("\n=== PER-SEED HOLM MCNEMAR ON STRICT EVENT-DISJOINT SUBSET ===")
        for label, p in loaded.items():
            if label == "M0a_Clean_Base":
                continue
            raw_ps = []
            diffs = []
            for s_idx in range(len(SEEDS)):
                p_val, _, _ = exact_mcnemar_test(base[s_idx][disjoint_mask], p[s_idx][disjoint_mask], y_disj)
                raw_ps.append(p_val)
                diffs.append((accuracy_score(y_disj, p[s_idx][disjoint_mask]) - accuracy_score(y_disj, base[s_idx][disjoint_mask])) * 100.0)
            adj = holm_bonferroni_correction(raw_ps)
            n_sig = sum(1 for x in adj if x < 0.05)
            print(f"  M0a -> {label:22s}: mean_diff={np.mean(diffs):+.2f}% | Holm sig {n_sig}/5 (max_p={max(adj):.3e})")


if __name__ == "__main__":
    main()
