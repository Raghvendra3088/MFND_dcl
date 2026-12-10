"""
train_unified_cfca_sahn.py
==========================
Unified Training & Evaluation Pipeline combining:
  - M0-M5 (CFCA-I): Dual-Bottleneck Cross-Attention, Importance Heads, Dual-Max L_FG, Inconsistency Head L_inc
  - SAHN-DCL: Overlap-Masked + Ambiguity-Filtered Bounded Contrastive Losses (SAHNSupCon, SAHNModal)
  - E1-E4 + V2 Fixes: Multi-Scale CLS+Local Pooling, End-to-End Fine-Tuned RoBERTa + Multi-Image CLIP/Swin/ViT,
    Fix 1 (patch_mask_k=3), Fix 2 (LayerNorm), Fix 4 (CosineAnnealingLR), Fix 5 (max_epochs=30, patience=15),
    strict learnable tau clamped in [0.05, 0.50], optional EMA, label smoothing, and text-group validation split.
"""

import os
import sys
import copy
import math
import time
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

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

torch.set_float32_matmul_precision("high")

from transformers import AutoTokenizer
from unified_cfca_sahn import UnifiedCFCASAHN, FGLoss
from sahn_losses import SAHNSupConLoss, SAHNModalityConsistencyLoss


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class UnifiedDataset:
    def __init__(self, v3_dir, csv_path, roberta_path, tok_max_len=192, meta_path=None, load_roberta_tok=True):
        v3_path = Path(v3_dir)
        print(f"Loading unified dataset from {v3_path}...", flush=True)

        # Keep large token/patch tensors in fp16 on CPU to keep host RAM < 3 GB per process
        self.clip_text_tok = torch.from_numpy(
            np.array(np.lib.format.open_memmap(v3_path / "clip_text_tok.npy", mode="r"))
        ).half()
        self.clip_text_mask = torch.from_numpy(
            np.array(np.lib.format.open_memmap(v3_path / "clip_text_mask.npy", mode="r"))
        )
        self.clip_patch = torch.from_numpy(
            np.array(np.lib.format.open_memmap(v3_path / "clip_patch.npy", mode="r"))
        ).half()
        self.swin_patch = torch.from_numpy(
            np.array(np.lib.format.open_memmap(v3_path / "swin_patch.npy", mode="r"))
        ).half()

        self.clip_t_cls = torch.from_numpy(
            np.array(np.lib.format.open_memmap(v3_path / "clip_text_cls.npy", mode="r"))
        ).float()
        self.clip_i_cls = torch.from_numpy(
            np.array(np.lib.format.open_memmap(v3_path / "clip_img_cls.npy", mode="r"))
        ).float()
        self.swin_i_cls = torch.from_numpy(
            np.array(np.lib.format.open_memmap(v3_path / "swin_img_cls.npy", mode="r"))
        ).float()
        self.vit_i_cls = torch.from_numpy(
            np.array(np.lib.format.open_memmap(v3_path / "vit_img_cls.npy", mode="r"))
        ).float()
        self.labels = torch.from_numpy(np.load(v3_path / "labels.npy")).long()

        # Tokenize full Chinese text only when RoBERTa stream is enabled
        if load_roberta_tok:
            df = pd.read_csv(csv_path)
            assert len(df) == len(self.labels), f"Row count mismatch: {len(df)} vs {len(self.labels)}"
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
        else:
            self.rob_input_ids = None
            self.rob_attn_mask = None

        if meta_path is not None and Path(meta_path).exists():
            self.meta = torch.from_numpy(np.array(np.lib.format.open_memmap(meta_path, mode="r"))).float()
            assert len(self.meta) == len(self.labels)
        else:
            self.meta = None

        print(f"Loaded {len(self.labels)} samples cleanly.", flush=True)

    def __len__(self):
        return len(self.labels)


class FastUnifiedLoader:
    def __init__(self, ds, indices, batch_size=64, shuffle=True, generator=None):
        self.ds = ds
        self.indices = indices
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = generator
        self.n = len(indices)

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(self.n, generator=self.generator) if self.generator else torch.randperm(self.n)
            order = self.indices[perm]
        else:
            order = self.indices

        for i in range(0, self.n, self.batch_size):
            b = order[i:i + self.batch_size]
            yield (
                self.ds.clip_text_tok[b],
                self.ds.clip_text_mask[b],
                self.ds.clip_patch[b],
                self.ds.swin_patch[b],
                self.ds.clip_t_cls[b],
                self.ds.clip_i_cls[b],
                self.ds.swin_i_cls[b],
                self.ds.vit_i_cls[b],
                self.ds.rob_input_ids[b] if self.ds.rob_input_ids is not None else None,
                self.ds.rob_attn_mask[b] if self.ds.rob_attn_mask is not None else None,
                self.ds.meta[b] if self.ds.meta is not None else None,
                self.ds.labels[b],
            )

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size


def build_text_group_ids(clip_t_cls, sim_thresh=0.90):
    """Clusters near-duplicate texts strictly inside train split via cosine connected components."""
    with torch.no_grad():
        x = F.normalize(clip_t_cls, dim=-1)
        sim = (x @ x.T).numpy()
    N = sim.shape[0]
    parent = list(range(N))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    rows, cols = np.where(np.triu(sim, k=1) >= sim_thresh)
    for r, c in zip(rows, cols):
        pr, pc = find(int(r)), find(int(c))
        if pr != pc:
            parent[pc] = pr
    groups = np.array([find(i) for i in range(N)])
    return groups


def make_train_val_indices(ds, seed, val_frac=0.10, group_val=False):
    N = len(ds)
    gen = torch.Generator().manual_seed(seed)
    if not group_val:
        perm = torch.randperm(N, generator=gen)
        val_sz = int(N * val_frac)
        return perm[val_sz:], perm[:val_sz]

    groups = build_text_group_ids(ds.clip_t_cls, sim_thresh=0.90)
    uniq_groups = np.unique(groups)
    g_perm = torch.randperm(len(uniq_groups), generator=gen).numpy()
    val_idx, tr_idx = [], []
    target_val = int(N * val_frac)
    for gi in g_perm:
        members = np.where(groups == uniq_groups[gi])[0]
        if len(val_idx) < target_val:
            val_idx.extend(members.tolist())
        else:
            tr_idx.extend(members.tolist())
    return torch.tensor(tr_idx, dtype=torch.long), torch.tensor(val_idx, dtype=torch.long)


class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.steps = 0
        self.shadow = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].lerp_(v.detach(), 1.0 - d)

    def apply_to(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        state = model.state_dict()
        for k, v in self.shadow.items():
            state[k].copy_(v)
        return backup

    def restore(self, model, backup):
        state = model.state_dict()
        for k, v in backup.items():
            state[k].copy_(v)


@torch.no_grad()
def evaluate(model, loader, device, ema=None):
    model.eval()
    backup = ema.apply_to(model) if ema is not None else None
    all_preds, all_labels, all_probs = [], [], []
    for batch in loader:
        tt_c, tm_c, it_c, it_s, ct, ci, si, vi, r_ids, r_mask, meta, labels = batch
        tt_c = tt_c.to(device).float()
        tm_c = tm_c.to(device)
        it_c = it_c.to(device).float()
        it_s = it_s.to(device).float()
        ct, ci, si, vi = ct.to(device), ci.to(device), si.to(device), vi.to(device)
        r_ids = r_ids.to(device) if r_ids is not None else None
        r_mask = r_mask.to(device) if r_mask is not None else None
        meta = meta.to(device) if meta is not None else None

        out = model(tt_c, tm_c, it_c, it_s, ct, ci, si, vi, r_ids, r_mask, meta)
        probs = F.softmax(out["logits"], dim=-1).cpu()
        preds = probs.argmax(dim=-1)
        all_preds.append(preds)
        all_labels.append(labels)
        all_probs.append(probs)

    if backup is not None:
        ema.restore(model, backup)

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()

    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average=None, labels=[0, 1], zero_division=0)
    macro_f1 = precision_recall_fscore_support(all_labels, all_preds, average="macro", zero_division=0)[2]
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "f1_real": f1[0],
        "f1_fake": f1[1],
        "preds": all_preds,
        "probs": all_probs,
        "labels": all_labels,
    }


def make_cosine_warmup_lambda(warmup_epochs, max_epochs, min_ratio=0.05):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine
    return lr_lambda


def train_single_run(args, seed, full_train_ds, test_ds):
    set_seed(seed)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"

    tr_idx, va_idx = make_train_val_indices(full_train_ds, seed, val_frac=0.10, group_val=args.group_val)
    train_gen = torch.Generator().manual_seed(seed)
    train_loader = FastUnifiedLoader(full_train_ds, tr_idx, batch_size=args.bs, shuffle=True, generator=train_gen)
    val_loader = FastUnifiedLoader(full_train_ds, va_idx, batch_size=args.bs, shuffle=False)
    test_loader = FastUnifiedLoader(test_ds, torch.arange(len(test_ds)), batch_size=args.bs, shuffle=False)

    drop_temporal = not args.use_meta
    extra_dim = 2 if args.use_meta else 0
    if drop_temporal:
        assert extra_dim == 0, f"Clean config requires extra_dim=0, got {extra_dim}"
        assert full_train_ds.meta is None and test_ds.meta is None, "Temporal meta tensor leaked into clean dataset!"
    print(f"[VERIFY] drop_temporal={drop_temporal}, extra_dim={extra_dim}, use_roberta={not args.no_roberta}", flush=True)
    model = UnifiedCFCASAHN(
        roberta_path=args.roberta_path,
        d=128,
        heads=4,
        drop=args.dropout,
        extra_dim=extra_dim,
        word_mask_p=args.word_mask_p,
        patch_mask_k=args.patch_mask_k,
        freeze_roberta_layers=args.freeze_roberta_layers,
        stream_drop=args.stream_drop,
        use_roberta_stream=not args.no_roberta,
        use_inc=not args.no_inc,
        use_fg=not args.no_fg,
    ).to(device)

    # SAHN-DCL Losses with strict temperature bounds [0.05, 0.50]
    supcon_fn = SAHNSupConLoss(
        temperature=0.15,
        alpha=args.alpha_sample,
        beta=args.beta_ambiguity,
        use_sahn=not args.no_sahn,
        learnable_temp=True,
        min_temperature=0.05,
        max_temperature=0.50,
    ).to(device)
    modal_fn = SAHNModalityConsistencyLoss(
        temperature=0.10,
        alpha=args.alpha_modal,
        beta=args.beta_ambiguity,
        overlap_threshold=0.85,
        use_sahn=not args.no_sahn,
        learnable_temp=True,
        min_temperature=0.05,
        max_temperature=0.50,
    ).to(device)
    fg_loss = FGLoss(tau=0.15, tmin=0.05, tmax=0.50).to(device)

    # Differential LR parameter groups
    rob_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("roberta."):
            rob_params.append(param)
        else:
            head_params.append(param)
    loss_params = list(supcon_fn.parameters()) + list(modal_fn.parameters()) + list(fg_loss.parameters())

    param_groups = [{"params": head_params + loss_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if rob_params:
        param_groups.append({"params": rob_params, "lr": args.roberta_lr, "weight_decay": 0.01})

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = LambdaLR(optimizer, make_cosine_warmup_lambda(args.lr_warmup_epochs, args.max_epochs, min_ratio=0.05))
    ema = ModelEMA(model, decay=args.ema_decay) if args.use_ema else None
    ce_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    patience_counter = 0

    tag = f"{args.run_name}|seed={seed}"
    print(f"\n=== Training {tag} | train={len(tr_idx)} val={len(va_idx)} test={len(test_ds)} | group_val={args.group_val} ema={args.use_ema} meta={args.use_meta} ===", flush=True)

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        total_loss = 0.0

        # Change 3: Linear Warm-up Curriculum for L_FG and L_inc reaching full strength mid-training
        if epoch <= args.fg_warmup_epochs:
            cur_lam_fg = 0.0
            cur_lam_inc = 0.0
        else:
            frac = min(1.0, (epoch - args.fg_warmup_epochs) / max(1, args.fg_ramp_epochs))
            cur_lam_fg = args.lam_fg * frac
            cur_lam_inc = args.lam_inc * frac

        for batch in train_loader:
            tt_c, tm_c, it_c, it_s, ct, ci, si, vi, r_ids, r_mask, meta, labels = batch
            tt_c = tt_c.to(device).float()
            tm_c = tm_c.to(device)
            it_c = it_c.to(device).float()
            it_s = it_s.to(device).float()
            ct, ci, si, vi = ct.to(device), ci.to(device), si.to(device), vi.to(device)
            r_ids = r_ids.to(device) if r_ids is not None else None
            r_mask = r_mask.to(device) if r_mask is not None else None
            meta = meta.to(device) if meta is not None else None
            labels = labels.to(device)

            optimizer.zero_grad()
            out = model(tt_c, tm_c, it_c, it_s, ct, ci, si, vi, r_ids, r_mask, meta)

            loss = ce_fn(out["logits_joint"], labels)
            loss = loss + 0.85 * ce_fn(out["logits_clip"], labels)
            if out.get("logits_rob") is not None:
                loss = loss + 0.50 * ce_fn(out["logits_rob"], labels)
            if out.get("logits_meta") is not None:
                loss = loss + 0.50 * ce_fn(out["logits_meta"], labels)
            loss = loss + args.lam_s * supcon_fn(out["z_sample"], labels)
            loss = loss + args.lam_m * modal_fn(out["z_text"], out["z_image"])

            if (not args.no_fg) and cur_lam_fg > 0:
                l_fg = fg_loss(out["S_c"])
                if out["S_r"] is not None:
                    l_fg = l_fg + 0.5 * fg_loss(out["S_r"])
                loss = loss + cur_lam_fg * l_fg

            if (not args.no_inc) and cur_lam_inc > 0:
                loss = loss + cur_lam_inc * model.inc_loss(tt_c, tm_c, it_c, labels)

            if not torch.isfinite(loss):
                print(f"[WARNING] Non-finite loss at epoch {epoch}, stopping batch", flush=True)
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            total_loss += loss.item() * tt_c.size(0)

        scheduler.step()
        avg_loss = total_loss / len(tr_idx)
        val_m = evaluate(model, val_loader, device, ema=ema)

        tau_s = supcon_fn.get_temperature().item()
        tau_m = modal_fn.get_temperature().item()
        tau_fg = fg_loss.tau().item()
        lr_head = optimizer.param_groups[0]["lr"]

        if epoch % 3 == 0 or val_m["macro_f1"] > best_val_f1 or epoch == 1:
            print(
                f"Ep {epoch:02d} | Loss {avg_loss:.4f} | ValAcc {val_m['accuracy']*100:.2f}% | ValF1 {val_m['macro_f1']*100:.2f}% | "
                f"lr {lr_head:.2e} | fg {cur_lam_fg:.3f} | taus ({tau_s:.3f},{tau_m:.3f},{tau_fg:.3f})",
                flush=True
            )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            if ema is not None:
                bkp = ema.apply_to(model)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                ema.restore(model, bkp)
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch} (Best Ep {best_epoch:02d}, ValF1 {best_val_f1*100:.2f}%)", flush=True)
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_m = evaluate(model, test_loader, device, ema=None)
    print(
        f"[{args.run_name} Seed {seed} DONE] Test Acc: {test_m['accuracy']*100:.2f}% | "
        f"Macro F1: {test_m['macro_f1']*100:.2f}% (Real F1: {test_m['f1_real']*100:.2f}%, Fake F1: {test_m['f1_fake']*100:.2f}%) | "
        f"Best Ep: {best_epoch}",
        flush=True
    )

    out_dir = Path(args.pred_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"preds_{args.run_name}_seed{seed}.npy", test_m["preds"])
    np.save(out_dir / f"probs_{args.run_name}_seed{seed}.npy", test_m["probs"])
    return test_m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="Unified_V3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--roberta_lr", type=float, default=1.5e-5)
    ap.add_argument("--lr_warmup_epochs", type=int, default=2)
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--max_epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--fg_warmup_epochs", type=int, default=2)
    ap.add_argument("--fg_ramp_epochs", type=int, default=8)
    ap.add_argument("--lam_s", type=float, default=0.2)
    ap.add_argument("--lam_m", type=float, default=0.1)
    ap.add_argument("--lam_fg", type=float, default=0.15)
    ap.add_argument("--lam_inc", type=float, default=0.08)
    ap.add_argument("--alpha_sample", type=float, default=0.5)
    ap.add_argument("--alpha_modal", type=float, default=0.4)
    ap.add_argument("--beta_ambiguity", type=float, default=0.7)
    ap.add_argument("--word_mask_p", type=float, default=0.10)
    ap.add_argument("--patch_mask_k", type=int, default=3)
    ap.add_argument("--stream_drop", type=float, default=0.15)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--freeze_roberta_layers", type=int, default=10)
    ap.add_argument("--tok_max_len", type=int, default=192)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--use_ema", action="store_true")
    ap.add_argument("--group_val", action="store_true")
    ap.add_argument("--use_meta", action="store_true")
    ap.add_argument("--no_roberta", action="store_true")
    ap.add_argument("--no_sahn", action="store_true")
    ap.add_argument("--no_inc", action="store_true")
    ap.add_argument("--no_fg", action="store_true")
    ap.add_argument("--v3_root", default="./data/weibo/full_v3")
    ap.add_argument("--data_root", default="./data/weibo")
    ap.add_argument("--roberta_path", default="hfl/chinese-roberta-wwm-ext")
    ap.add_argument("--pred_dir", default="./predictions")
    args = ap.parse_args()

    tr_meta = f"{args.data_root}/tokens/train/meta.npy" if args.use_meta else None
    te_meta = f"{args.data_root}/tokens/test/meta.npy" if args.use_meta else None

    full_train_ds = UnifiedDataset(
        f"{args.v3_root}/train", f"{args.data_root}/weibo_train.csv", args.roberta_path,
        tok_max_len=args.tok_max_len, meta_path=tr_meta, load_roberta_tok=not args.no_roberta
    )
    test_ds = UnifiedDataset(
        f"{args.v3_root}/test", f"{args.data_root}/weibo_test.csv", args.roberta_path,
        tok_max_len=args.tok_max_len, meta_path=te_meta, load_roberta_tok=not args.no_roberta
    )
    train_single_run(args, args.seed, full_train_ds, test_ds)


if __name__ == "__main__":
    main()
