"""
train_pheme_unified.py
======================
Unified CFCA-I + SAHN-DCL + RoBERTa-Base + Swin-Base + ViT-Base training on PHEME
(train=3889, val=556, test=1112 across 5 seeds [42, 123, 129, 2024, 3407]).

Reuses UnifiedCFCASAHN, FGLoss, SAHNSupConLoss, SAHNModalityConsistencyLoss, and ModelEMA,
while masking contrastive modality/fine-grained/inconsistency losses cleanly to real-image
posts (`has_img=True`, ~37% of PHEME) to prevent black-fallback contrastive collapse.
"""

import os
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import AutoTokenizer
import sys as _sys
from pathlib import Path as _Path
for _sub in ("models", "training", "evaluation"):
    _p = str(_Path(__file__).resolve().parents[1] / _sub)
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
from unified_cfca_sahn import UnifiedCFCASAHN, FGLoss
from sahn_losses import SAHNSupConLoss, SAHNModalityConsistencyLoss
from train_unified_cfca_sahn import ModelEMA, make_cosine_warmup_lambda, set_seed


class PhemeUnifiedDataset:
    def __init__(self, split_dir, csv_path, roberta_path, tok_max_len=128, use_ocr=False):
        p = Path(split_dir)
        self.clip_text_tok = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "clip_text_tok.npy", mode="r"))).half()
        self.clip_text_mask = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "clip_text_mask.npy", mode="r")))
        self.clip_patch = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "clip_patch.npy", mode="r"))).half()
        self.swin_patch = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "swin_patch.npy", mode="r"))).half()
        self.clip_t_cls = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "clip_text_cls.npy", mode="r"))).float()
        self.clip_i_cls = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "clip_img_cls.npy", mode="r"))).float()
        self.swin_i_cls = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "swin_img_cls.npy", mode="r"))).float()
        self.vit_i_cls = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "vit_img_cls.npy", mode="r"))).float()
        self.has_img = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "has_img.npy", mode="r"))).bool()
        self.labels = torch.from_numpy(np.load(p / "labels.npy")).long()

        # Zero out dummy black fallback image features where no image exists (matching zero-padding protocol)
        no_img = ~self.has_img
        self.clip_patch[no_img] = 0.0
        self.swin_patch[no_img] = 0.0
        self.clip_i_cls[no_img] = 0.0
        self.swin_i_cls[no_img] = 0.0
        self.vit_i_cls[no_img] = 0.0

        if use_ocr and (p / "ocr_text_cls.npy").exists():
            self.ocr_cls = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "ocr_text_cls.npy", mode="r"))).float()
            self.ocr_tok = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "ocr_text_tok.npy", mode="r"))).half()
            self.ocr_mask = torch.from_numpy(np.array(np.lib.format.open_memmap(p / "ocr_text_mask.npy", mode="r")))
            self.has_ocr = torch.from_numpy(np.load(p / "has_ocr.npy")).float() * self.has_img.float()
            self.ocr_cls[no_img] = 0.0
            self.ocr_tok[no_img] = 0.0
        else:
            self.ocr_cls = None
            self.ocr_tok = None
            self.ocr_mask = None
            self.has_ocr = None

        df = pd.read_csv(csv_path)
        assert len(df) == len(self.labels)
        tok = AutoTokenizer.from_pretrained(roberta_path, local_files_only=os.path.isdir(roberta_path))
        enc = tok(
            df["text"].fillna("").tolist(),
            padding="max_length",
            truncation=True,
            max_length=tok_max_len,
            return_tensors="pt",
        )
        self.rob_input_ids = enc["input_ids"]
        self.rob_attn_mask = enc["attention_mask"]

    def __len__(self):
        return len(self.labels)


class PhemeLoader:
    def __init__(self, ds, batch_size=64, shuffle=True, generator=None):
        self.ds = ds
        self.bs = batch_size
        self.shuffle = shuffle
        self.gen = generator
        self.n = len(ds)

    def __iter__(self):
        order = torch.randperm(self.n, generator=self.gen) if self.shuffle else torch.arange(self.n)
        for i in range(0, self.n, self.bs):
            b = order[i:i + self.bs]
            yield (
                self.ds.clip_text_tok[b],
                self.ds.clip_text_mask[b],
                self.ds.clip_patch[b],
                self.ds.swin_patch[b],
                self.ds.clip_t_cls[b],
                self.ds.clip_i_cls[b],
                self.ds.swin_i_cls[b],
                self.ds.vit_i_cls[b],
                self.ds.rob_input_ids[b],
                self.ds.rob_attn_mask[b],
                self.ds.ocr_cls[b] if self.ds.ocr_cls is not None else None,
                self.ds.ocr_tok[b] if self.ds.ocr_tok is not None else None,
                self.ds.ocr_mask[b] if self.ds.ocr_mask is not None else None,
                self.ds.has_ocr[b] if self.ds.has_ocr is not None else None,
                self.ds.has_img[b],
                self.ds.labels[b],
            )


@torch.no_grad()
def evaluate_pheme(model, loader, device, ema=None):
    model.eval()
    backup = ema.apply_to(model) if ema is not None else None
    all_preds, all_labels, all_probs = [], [], []
    for batch in loader:
        tt_c, tm_c, it_c, it_s, ct, ci, si, vi, r_ids, r_mask, o_cls, o_tok, o_mask, h_ocr, has_img, labels = batch
        meta = has_img.float().unsqueeze(-1).to(device)
        out = model(
            tt_c.to(device).float(), tm_c.to(device), it_c.to(device).float(), it_s.to(device).float(),
            ct.to(device), ci.to(device), si.to(device), vi.to(device),
            r_ids.to(device), r_mask.to(device), meta,
            o_cls.to(device) if o_cls is not None else None,
            o_tok.to(device).float() if o_tok is not None else None,
            o_mask.to(device) if o_mask is not None else None,
            h_ocr.to(device) if h_ocr is not None else None,
        )
        probs = F.softmax(out["logits"], dim=-1).cpu()
        all_preds.append(probs.argmax(dim=-1))
        all_labels.append(labels)
        all_probs.append(probs)

    if backup is not None:
        ema.restore(model, backup)

    preds = torch.cat(all_preds).numpy()
    y = torch.cat(all_labels).numpy()
    probs = torch.cat(all_probs).numpy()
    acc = accuracy_score(y, preds)
    p_cls, r_cls, f1_cls, _ = precision_recall_fscore_support(y, preds, average=None, labels=[0, 1], zero_division=0)
    macro_f1 = float(np.mean(f1_cls))
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "prec_fake": p_cls[1],
        "rec_fake": r_cls[1],
        "f1_fake": f1_cls[1],
        "f1_real": f1_cls[0],
        "preds": preds,
        "probs": probs,
    }


def train_pheme_seed(args, seed, tr_ds, va_ds, te_ds):
    set_seed(seed)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    gen = torch.Generator().manual_seed(seed)
    train_loader = PhemeLoader(tr_ds, batch_size=args.bs, shuffle=True, generator=gen)
    val_loader = PhemeLoader(va_ds, batch_size=args.bs, shuffle=False)
    test_loader = PhemeLoader(te_ds, batch_size=args.bs, shuffle=False)

    model = UnifiedCFCASAHN(
        roberta_path=args.roberta_path,
        d_clip=512,
        d_swin=1024,
        d_vit=768,
        d_rob=768,
        d=128,
        heads=4,
        drop=args.dropout,
        extra_dim=1,  # binary has_img flag
        word_mask_p=args.word_mask_p,
        patch_mask_k=args.patch_mask_k,
        freeze_roberta_layers=args.freeze_roberta_layers,
        stream_drop=args.stream_drop,
        branch_weights=tuple(args.branch_weights),
        use_roberta_stream=not args.no_roberta,
        use_inc=True,
        use_fg=True,
        use_ocr=args.use_ocr,
        ocr_deep=args.ocr_deep,
        use_aux_vis=not args.no_aux_vis,
        gate_aux_vis=args.gate_aux_vis,
        lora_r=args.lora_r,
        decoupled_rob=args.decoupled_rob,
        uncertainty_gate=args.uncertainty_gate,
    ).to(device)

    supcon_fn = SAHNSupConLoss(
        temperature=0.15, alpha=0.5, beta=0.7, use_sahn=True,
        learnable_temp=True, min_temperature=0.05, max_temperature=0.50,
    ).to(device)
    modal_fn = SAHNModalityConsistencyLoss(
        temperature=0.10, alpha=0.4, beta=0.7, overlap_threshold=0.85, use_sahn=True,
        learnable_temp=True, min_temperature=0.05, max_temperature=0.50,
    ).to(device)
    fg_loss = FGLoss(tau=0.15, tmin=0.05, tmax=0.50).to(device)

    rob_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("roberta.") and not n.startswith("roberta.pooler."):
            rob_params.append(p)
        else:
            head_params.append(p)
    loss_params = list(supcon_fn.parameters()) + list(modal_fn.parameters()) + list(fg_loss.parameters())
    param_groups = [{"params": head_params + loss_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if rob_params:
        r_lr = args.lora_lr if args.lora_r > 0 else args.roberta_lr
        param_groups.append({"params": rob_params, "lr": r_lr, "weight_decay": 0.01})
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = LambdaLR(optimizer, make_cosine_warmup_lambda(2, args.max_epochs, min_ratio=0.05))
    ema = ModelEMA(model, decay=0.995)
    ce_w = torch.tensor([1.0, args.pos_weight], dtype=torch.float32, device=device)
    ce_fn = nn.CrossEntropyLoss(weight=ce_w, label_smoothing=0.05)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    patience = 0

    print(f"\n=== PHEME Unified | Seed {seed} | train={len(tr_ds)} val={len(va_ds)} test={len(te_ds)} ===", flush=True)
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        total_loss = 0.0
        frac = 0.0 if epoch <= 2 else min(1.0, (epoch - 2) / 8.0)
        cur_fg = args.lam_fg * frac
        cur_inc = args.lam_inc * frac

        for batch in train_loader:
            tt_c, tm_c, it_c, it_s, ct, ci, si, vi, r_ids, r_mask, o_cls, o_tok, o_mask, h_ocr, has_img, labels = batch
            tt_c = tt_c.to(device).float()
            tm_c = tm_c.to(device)
            it_c = it_c.to(device).float()
            it_s = it_s.to(device).float()
            ct, ci, si, vi = ct.to(device), ci.to(device), si.to(device), vi.to(device)
            r_ids, r_mask = r_ids.to(device), r_mask.to(device)
            o_cls = o_cls.to(device) if o_cls is not None else None
            o_tok = o_tok.to(device).float() if o_tok is not None else None
            o_mask = o_mask.to(device) if o_mask is not None else None
            h_ocr = h_ocr.to(device) if h_ocr is not None else None
            hi = has_img.to(device)
            meta = hi.float().unsqueeze(-1)
            labels = labels.to(device)

            optimizer.zero_grad()
            out = model(tt_c, tm_c, it_c, it_s, ct, ci, si, vi, r_ids, r_mask, meta, o_cls, o_tok, o_mask, h_ocr)

            loss = ce_fn(out["logits_joint"], labels) + 0.85 * ce_fn(out["logits_clip"], labels)
            if out.get("logits_rob") is not None:
                loss = loss + 0.50 * ce_fn(out["logits_rob"], labels)
                if args.lam_kd > 0:
                    T_kd = 2.0
                    p_clip_t = F.softmax(out["logits_clip"].detach() / T_kd, dim=-1)
                    p_rob_t = F.softmax(out["logits_rob"].detach() / T_kd, dim=-1)
                    l_kd = (T_kd ** 2) * (
                        F.kl_div(F.log_softmax(out["logits_rob"] / T_kd, dim=-1), p_clip_t, reduction="batchmean")
                        + 0.5 * F.kl_div(F.log_softmax(out["logits_clip"] / T_kd, dim=-1), p_rob_t, reduction="batchmean")
                    )
                    loss = loss + args.lam_kd * l_kd
            if out.get("logits_meta") is not None:
                loss = loss + 0.30 * ce_fn(out["logits_meta"], labels)

            loss = loss + 0.2 * supcon_fn(out["z_sample"], labels)

            # Filter modal / FG / inc strictly to samples with real images
            if hi.sum() >= 4:
                loss = loss + 0.1 * modal_fn(out["z_text"][hi], out["z_image"][hi])
                if cur_fg > 0:
                    sc_hi = out["S_c"][hi][:, hi]
                    l_fg = fg_loss(sc_hi)
                    if out["S_r"] is not None:
                        l_fg = l_fg + 0.5 * fg_loss(out["S_r"][hi][:, hi])
                    if args.lam_ocr > 0 and out.get("S_ocr") is not None and h_ocr is not None:
                        ocr_idx = (h_ocr > 0.5).nonzero().squeeze(-1)
                        if ocr_idx.numel() >= 4:
                            l_fg = l_fg + args.lam_ocr * fg_loss(out["S_ocr"][ocr_idx][:, ocr_idx])
                    loss = loss + cur_fg * l_fg
                if cur_inc > 0:
                    loss = loss + cur_inc * model.inc_loss(tt_c[hi], tm_c[hi], it_c[hi], labels[hi])
                    if args.ocr_deep and args.lam_inc_ocr > 0 and o_cls is not None and h_ocr is not None:
                        loss = loss + args.lam_inc_ocr * model.inc_ocr_loss(tt_c, tm_c, o_cls, h_ocr, labels)

            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            total_loss += loss.item() * tt_c.size(0)

        scheduler.step()
        val_m = evaluate_pheme(model, val_loader, device, ema=ema)
        val_score = 0.5 * val_m["accuracy"] + 0.5 * val_m["macro_f1"]

        if epoch % 3 == 0 or val_score > best_score or epoch == 1:
            print(
                f"Ep {epoch:02d} | Loss {total_loss/len(tr_ds):.4f} | ValAcc {val_m['accuracy']*100:.2f}% | "
                f"ValFakeF1 {val_m['f1_fake']*100:.2f}% | ValMacF1 {val_m['macro_f1']*100:.2f}%",
                flush=True,
            )

        if epoch >= args.min_epochs:
            if val_score > best_score:
                best_score = val_score
                bkp = ema.apply_to(model)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ema.restore(model, bkp)
                best_epoch = epoch
                patience = 0
            else:
                patience += 1
                if patience >= args.patience:
                    print(f"Early stopping at epoch {epoch} (Best Ep {best_epoch:02d})", flush=True)
                    break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    tm = evaluate_pheme(model, test_loader, device, ema=None)
    print(
        f"[{args.run_name} Seed {seed} DONE] Test Acc: {tm['accuracy']*100:.2f}% | Fake Prec: {tm['prec_fake']*100:.2f}% | "
        f"Fake Rec: {tm['rec_fake']*100:.2f}% | Fake F1: {tm['f1_fake']*100:.2f}% | Macro F1: {tm['macro_f1']*100:.2f}% | Best Ep: {best_epoch}",
        flush=True,
    )

    out_dir = Path(args.pred_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"preds_{args.run_name}_seed{seed}.npy", tm["preds"])
    np.save(out_dir / f"probs_{args.run_name}_seed{seed}.npy", tm["probs"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="PHEME_Unified")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--roberta_lr", type=float, default=1.5e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--max_epochs", type=int, default=30)
    ap.add_argument("--min_epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--pos_weight", type=float, default=1.3)
    ap.add_argument("--lam_fg", type=float, default=0.15)
    ap.add_argument("--lam_inc", type=float, default=0.08)
    ap.add_argument("--word_mask_p", type=float, default=0.10)
    ap.add_argument("--patch_mask_k", type=int, default=3)
    ap.add_argument("--stream_drop", type=float, default=0.15)
    ap.add_argument("--freeze_roberta_layers", type=int, default=8)
    ap.add_argument("--branch_weights", type=float, nargs=3, default=[0.40, 0.40, 0.20])
    ap.add_argument("--no_roberta", action="store_true")
    ap.add_argument("--use_ocr", action="store_true")
    ap.add_argument("--ocr_deep", action="store_true")
    ap.add_argument("--lam_ocr", type=float, default=0.35)
    ap.add_argument("--lam_inc_ocr", type=float, default=0.08)
    ap.add_argument("--no_aux_vis", action="store_true")
    ap.add_argument("--gate_aux_vis", action="store_true")
    ap.add_argument("--lora_r", type=int, default=0)
    ap.add_argument("--lora_lr", type=float, default=1.5e-4)
    ap.add_argument("--decoupled_rob", action="store_true")
    ap.add_argument("--uncertainty_gate", action="store_true")
    ap.add_argument("--lam_kd", type=float, default=0.0)
    ap.add_argument("--v3_root", default="./data/pheme/full_v3")
    ap.add_argument("--data_root", default="./data/pheme")
    ap.add_argument("--roberta_path", default="FacebookAI/roberta-base")
    ap.add_argument("--pred_dir", default="./predictions")
    args = ap.parse_args()

    tr_ds = PhemeUnifiedDataset(f"{args.v3_root}/train", f"{args.data_root}/pheme_train.csv", args.roberta_path, use_ocr=args.use_ocr)
    va_ds = PhemeUnifiedDataset(f"{args.v3_root}/val", f"{args.data_root}/pheme_val.csv", args.roberta_path, use_ocr=args.use_ocr)
    te_ds = PhemeUnifiedDataset(f"{args.v3_root}/test", f"{args.data_root}/pheme_test.csv", args.roberta_path, use_ocr=args.use_ocr)
    train_pheme_seed(args, args.seed, tr_ds, va_ds, te_ds)


if __name__ == "__main__":
    main()
