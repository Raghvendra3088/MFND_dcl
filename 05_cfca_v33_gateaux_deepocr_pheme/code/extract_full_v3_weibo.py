"""
extract_full_v3_weibo.py
========================
Extracts upgraded clean multimodal representations for Weibo (7,531 train / 1,996 test):
  1. Full-length Chinese-CLIP ViT-H-14 text tokens at L=160 (covering >95% of Weibo post length)
     + global text CLS embedding [N, 1024].
  2. Multi-image averaged Chinese-CLIP ViT-H-14 spatial patches (7x7=49, [N, 49, 1024])
     + global image CLS [N, 1024] (matches Base Paper Sec. 3.3 multi-image averaging).
  3. Multi-image averaged Swin-Base (22k->1k) spatial patches [N, 49, 1024] + CLS [N, 1024].
  4. Multi-image averaged ViT-Base/16 global CLS [N, 768].
  5. Strictly zero temporal metadata! Exact CSV row order preserved for paired tests.
"""

import argparse
import glob
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms
from tqdm import tqdm
from transformers import ViTImageProcessor, ViTModel
import cn_clip.clip as clip
from cn_clip.clip import load_from_name


def build_multi_image_lookup(raw_dir):
    raw_path = Path(raw_dir)
    all_imgs = {}
    stem_imgs = {}
    for folder in ["nonrumor_images", "rumor_images"]:
        fdir = raw_path / folder
        if fdir.exists():
            for fname in os.listdir(fdir):
                full = str(fdir / fname)
                all_imgs[fname] = full
                stem = os.path.splitext(fname)[0]
                stem_imgs.setdefault(stem, full)

    post_to_imgs = {}
    for txt_file in ["train_rumor.txt", "train_nonrumor.txt", "test_rumor.txt", "test_nonrumor.txt"]:
        p = raw_path / "tweets" / txt_file
        if not p.exists():
            continue
        lines = [l.strip() for l in open(p, encoding="utf-8", errors="ignore")]
        for i in range(0, len(lines) - 2, 3):
            pid = str(lines[i].split("|")[0]).strip()
            urls = [u.strip() for u in lines[i + 1].split("|") if u.strip() and u.strip() != "null"]
            resolved = []
            for u in urls:
                b = os.path.basename(u)
                stem = os.path.splitext(b)[0]
                if b in all_imgs:
                    resolved.append(all_imgs[b])
                elif stem in stem_imgs:
                    resolved.append(stem_imgs[stem])
            if pid not in post_to_imgs or len(resolved) > len(post_to_imgs[pid]):
                post_to_imgs[pid] = resolved
    return post_to_imgs


@torch.no_grad()
def extract_split(csv_path, out_dir, post_to_imgs, device, L=160, bs=32, models=None, clip_vis_only=False):
    clip_model, clip_preprocess, swin_model, swin_tf, vit_proc, vit_model = models
    df = pd.read_csv(csv_path)
    N = len(df)
    D = 1024
    os.makedirs(out_dir, exist_ok=True)

    if clip_vis_only:
        T_tok = T_mask = T_cls = S_patch = S_cls = Vit_cls = None
        V_patch = np.lib.format.open_memmap(f"{out_dir}/clip_patch.npy", "w+", np.float16, (N, 49, D))
        V_cls = np.lib.format.open_memmap(f"{out_dir}/clip_img_cls.npy", "w+", np.float32, (N, D))
    else:
        T_tok = np.lib.format.open_memmap(f"{out_dir}/clip_text_tok.npy", "w+", np.float16, (N, L, D))
        T_mask = np.lib.format.open_memmap(f"{out_dir}/clip_text_mask.npy", "w+", np.bool_, (N, L))
        T_cls = np.lib.format.open_memmap(f"{out_dir}/clip_text_cls.npy", "w+", np.float32, (N, D))
        V_patch = np.lib.format.open_memmap(f"{out_dir}/clip_patch.npy", "w+", np.float16, (N, 49, D))
        V_cls = np.lib.format.open_memmap(f"{out_dir}/clip_img_cls.npy", "w+", np.float32, (N, D))
        S_patch = np.lib.format.open_memmap(f"{out_dir}/swin_patch.npy", "w+", np.float16, (N, 49, D))
        S_cls = np.lib.format.open_memmap(f"{out_dir}/swin_img_cls.npy", "w+", np.float32, (N, D))
        Vit_cls = np.lib.format.open_memmap(f"{out_dir}/vit_img_cls.npy", "w+", np.float32, (N, 768))
        np.save(f"{out_dir}/labels.npy", df["label"].values.astype(np.int64))
        np.save(f"{out_dir}/post_ids.npy", df["post_id"].values)

    fallback_img = Image.new("RGB", (224, 224), (0, 0, 0))
    v = clip_model.visual
    base_dir = os.path.dirname(os.path.abspath(csv_path))

    t0 = time.time()
    for s in tqdm(range(0, N, bs), desc=f"Extract {Path(csv_path).name}"):
        e = min(s + bs, N)
        rows = df.iloc[s:e]
        B_curr = len(rows)

        if not clip_vis_only:
            # 1. Text tokens & CLS (L=160)
            texts = rows["text"].fillna("").tolist()
            ti = clip.tokenize(texts, context_length=L).to(device)
            t_mask = (ti != 0).cpu().numpy()

            text_out = clip_model.bert(ti)
            th = text_out[0]
            if isinstance(clip_model.text_projection, torch.Tensor):
                tp = th @ clip_model.text_projection
            else:
                tp = clip_model.text_projection(th)
            tp = F.normalize(tp, dim=-1)

            # CLS representation = normalized projected [CLS] token (matches clip.encode_text)
            t_cls = F.normalize(clip_model.encode_text(ti).float(), dim=-1)

            T_tok[s:e] = tp.float().cpu().numpy().astype(np.float16)
            T_mask[s:e] = t_mask
            T_cls[s:e] = t_cls.cpu().numpy()

        # 2. Gather ALL images for this batch, keep per-sample slice boundaries
        batch_imgs = []
        sample_slices = []
        for _, row in rows.iterrows():
            pid = str(row["post_id"]).strip()
            candidates = list(post_to_imgs.get(pid, []))
            csv_p = str(row.get("image_path", ""))
            if csv_p and "MISSING" not in csv_p:
                norm_p = os.path.normpath(os.path.join(base_dir, csv_p))
                if os.path.exists(norm_p) and norm_p not in candidates:
                    candidates.insert(0, norm_p)

            loaded = []
            for p in candidates[:9]:  # Weibo max 9 images
                try:
                    with Image.open(p) as im:
                        loaded.append(im.convert("RGB"))
                except Exception:
                    continue
            if not loaded:
                loaded = [fallback_img]
            start_i = len(batch_imgs)
            batch_imgs.extend(loaded)
            sample_slices.append((start_i, len(batch_imgs)))

        # Process all images in sub-chunks of 64 to keep VRAM bounded
        M_tot = len(batch_imgs)
        all_v_patch = torch.empty((M_tot, 49, D), dtype=torch.float32)
        all_v_cls = torch.empty((M_tot, D), dtype=torch.float32)
        all_s_patch = torch.empty((M_tot, 49, D), dtype=torch.float32)
        all_s_cls = torch.empty((M_tot, D), dtype=torch.float32)
        all_vit_cls = torch.empty((M_tot, 768), dtype=torch.float32)

        chunk = 64
        for c0 in range(0, M_tot, chunk):
            c1 = min(c0 + chunk, M_tot)
            sub_imgs = batch_imgs[c0:c1]

            # Chinese-CLIP Visual
            px = torch.stack([clip_preprocess(im) for im in sub_imgs], dim=0).to(device).to(v.conv1.weight.dtype)
            x = v.conv1(px)
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            x = torch.cat([
                v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
                x
            ], dim=1)
            x = x + v.positional_embedding.to(x.dtype)
            x = v.ln_pre(x)
            x = x.permute(1, 0, 2)  # NLD -> LND (required by cn_clip VisualTransformer)
            x = v.transformer(x)
            x = x.permute(1, 0, 2)  # LND -> NLD
            x = v.ln_post(x)

            cls_tok = x[:, 0]
            patch_tok = x[:, 1:]
            if isinstance(v.proj, torch.Tensor):
                vc = F.normalize((cls_tok @ v.proj).float(), dim=-1)
                vp = F.normalize((patch_tok @ v.proj).float(), dim=-1)
            else:
                vc = F.normalize(v.proj(cls_tok).float(), dim=-1)
                vp = F.normalize(v.proj(patch_tok).float(), dim=-1)

            g = int(vp.shape[1] ** 0.5)
            vp_grid = vp.transpose(1, 2).reshape(vp.shape[0], D, g, g)
            vp_pooled = F.adaptive_avg_pool2d(vp_grid, (7, 7)).flatten(2).transpose(1, 2)
            vp_pooled = F.normalize(vp_pooled, dim=-1)

            all_v_cls[c0:c1] = vc.cpu()
            all_v_patch[c0:c1] = vp_pooled.cpu()

            if not clip_vis_only:
                # Swin-Base
                sx = torch.stack([swin_tf(im) for im in sub_imgs], dim=0).to(device)
                sf = swin_model.forward_features(sx)  # [B, 7, 7, 1024]
                sc = F.normalize(swin_model.forward_head(sf, pre_logits=True).float(), dim=-1)
                sp = F.normalize(sf.reshape(sf.shape[0], 49, D).float(), dim=-1)
                all_s_cls[c0:c1] = sc.cpu()
                all_s_patch[c0:c1] = sp.cpu()

                # ViT-Base
                vit_inp = vit_proc(images=sub_imgs, return_tensors="pt").to(device)
                vit_out = vit_model(**vit_inp).last_hidden_state[:, 0, :].float()
                all_vit_cls[c0:c1] = F.normalize(vit_out, dim=-1).cpu()

        # Average across multiple images per post
        for b_i, (a0, a1) in enumerate(sample_slices):
            idx = s + b_i
            vp_mean = F.normalize(all_v_patch[a0:a1].mean(dim=0), dim=-1)
            vc_mean = F.normalize(all_v_cls[a0:a1].mean(dim=0), dim=-1)
            V_patch[idx] = vp_mean.numpy().astype(np.float16)
            V_cls[idx] = vc_mean.numpy()
            if not clip_vis_only:
                sp_mean = F.normalize(all_s_patch[a0:a1].mean(dim=0), dim=-1)
                sc_mean = F.normalize(all_s_cls[a0:a1].mean(dim=0), dim=-1)
                vit_mean = F.normalize(all_vit_cls[a0:a1].mean(dim=0), dim=-1)
                S_patch[idx] = sp_mean.numpy().astype(np.float16)
                S_cls[idx] = sc_mean.numpy()
                Vit_cls[idx] = vit_mean.numpy()

    for m in (T_tok, T_mask, T_cls, V_patch, V_cls, S_patch, S_cls, Vit_cls):
        if m is not None:
            m.flush()
    print(f"Done {out_dir} ({N} samples) in {time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--L", type=int, default=160)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--raw_dir", default="./weibo_raw")
    ap.add_argument("--data_dir", default="./data/weibo")
    ap.add_argument("--out_root", default="./data/weibo/full_v3")
    ap.add_argument("--model_dir", default="./checkpoints")
    ap.add_argument("--clip_vis_only", action="store_true")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    print(f"Loading models onto {device} (clip_vis_only={args.clip_vis_only})...")
    clip_model, clip_preprocess = load_from_name("ViT-H-14", device=device, download_root=args.model_dir)
    clip_model.eval()

    if args.clip_vis_only:
        swin_model = swin_tf = vit_proc = vit_model = None
    else:
        swin_model = timm.create_model("swin_base_patch4_window7_224.ms_in22k_ft_in1k", pretrained=True, num_classes=0)
        swin_model = swin_model.to(device).eval()
        swin_tf = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        vit_proc = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
        vit_model = ViTModel.from_pretrained("google/vit-base-patch16-224").to(device).eval()

    post_to_imgs = build_multi_image_lookup(args.raw_dir)
    print(f"Built multi-image index for {len(post_to_imgs)} posts.")

    models = (clip_model, clip_preprocess, swin_model, swin_tf, vit_proc, vit_model)
    extract_split(f"{args.data_dir}/weibo_train.csv", f"{args.out_root}/train", post_to_imgs, device, L=args.L, bs=args.bs, models=models, clip_vis_only=args.clip_vis_only)
    extract_split(f"{args.data_dir}/weibo_test.csv", f"{args.out_root}/test", post_to_imgs, device, L=args.L, bs=args.bs, models=models, clip_vis_only=args.clip_vis_only)


if __name__ == "__main__":
    main()
