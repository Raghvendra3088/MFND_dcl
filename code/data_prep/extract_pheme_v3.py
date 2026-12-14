"""
extract_pheme_v3.py
===================
Extracts clean multimodal token/patch + CLS features for PHEME (train=3889, val=556, test=1112):
  - OpenAI CLIP ViT-B/16 (L=77 text tokens + CLS, 7x7=49 pooled patches + CLS, 512-d) via offline safetensors
  - Swin-Base (7x7=49 spatial patches + CLS, 1024-d) via offline timm safetensors
  - ViT-Base-patch16-224 (CLS, 768-d)
  - has_img.npy boolean mask (~37% have real images, ~63% text-only)

Saves into ./data/pheme/full_v3/{train,val,test}/
"""

import os
import glob
import time
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torchvision import transforms
from safetensors.torch import load_file
import timm
from transformers import CLIPModel, CLIPConfig, CLIPProcessor, ViTImageProcessor, ViTModel


def safe_load_image(path):
    if not path or not isinstance(path, str) or not os.path.exists(path):
        return Image.new("RGB", (224, 224), (0, 0, 0)), False
    try:
        with Image.open(path) as im:
            return im.convert("RGB"), True
    except Exception:
        return Image.new("RGB", (224, 224), (0, 0, 0)), False


@torch.no_grad()
def extract_split(csv_path, out_dir, device, bs, models):
    clip_m, clip_proc, swin_m, swin_tf, vit_proc, vit_m = models
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    N = len(df)
    L = 77

    np.save(os.path.join(out_dir, "labels.npy"), df["label"].values.astype(np.int64))
    np.save(os.path.join(out_dir, "tweet_ids.npy"), df["tweet_id"].values.astype(np.int64))

    T_tok = np.lib.format.open_memmap(os.path.join(out_dir, "clip_text_tok.npy"), mode="w+", dtype=np.float16, shape=(N, L, 512))
    T_mask = np.lib.format.open_memmap(os.path.join(out_dir, "clip_text_mask.npy"), mode="w+", dtype=bool, shape=(N, L))
    T_cls = np.lib.format.open_memmap(os.path.join(out_dir, "clip_text_cls.npy"), mode="w+", dtype=np.float32, shape=(N, 512))
    V_patch = np.lib.format.open_memmap(os.path.join(out_dir, "clip_patch.npy"), mode="w+", dtype=np.float16, shape=(N, 49, 512))
    V_cls = np.lib.format.open_memmap(os.path.join(out_dir, "clip_img_cls.npy"), mode="w+", dtype=np.float32, shape=(N, 512))
    S_patch = np.lib.format.open_memmap(os.path.join(out_dir, "swin_patch.npy"), mode="w+", dtype=np.float16, shape=(N, 49, 1024))
    S_cls = np.lib.format.open_memmap(os.path.join(out_dir, "swin_img_cls.npy"), mode="w+", dtype=np.float32, shape=(N, 1024))
    Vit_cls = np.lib.format.open_memmap(os.path.join(out_dir, "vit_img_cls.npy"), mode="w+", dtype=np.float32, shape=(N, 768))
    Has_img = np.lib.format.open_memmap(os.path.join(out_dir, "has_img.npy"), mode="w+", dtype=bool, shape=(N,))

    texts = df["text"].fillna("").astype(str).tolist()
    paths = df["media_url"].fillna("").astype(str).tolist()

    t0 = time.time()
    for s in tqdm(range(0, N, bs), desc=f"Extract {os.path.basename(csv_path)}"):
        e = min(s + bs, N)
        b_texts = texts[s:e]
        loaded = [safe_load_image(p) for p in paths[s:e]]
        b_imgs = [im for im, _ in loaded]
        b_flags = np.array([fl for _, fl in loaded], dtype=bool)
        Has_img[s:e] = b_flags

        # OpenAI CLIP ViT-B/16 Text + Vision
        inp = clip_proc(
            text=b_texts,
            images=b_imgs,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=L,
        )
        input_ids = inp["input_ids"].to(device)
        attn_mask = inp["attention_mask"].to(device)
        pixel_values = inp["pixel_values"].to(device)

        tout = clip_m.text_model(input_ids=input_ids, attention_mask=attn_mask)
        t_seq = F.normalize(clip_m.text_projection(tout.last_hidden_state).float(), dim=-1)
        t_cls = F.normalize(clip_m.text_projection(tout.pooler_output).float(), dim=-1)

        T_tok[s:e] = t_seq.cpu().numpy().astype(np.float16)
        T_mask[s:e] = attn_mask.bool().cpu().numpy()
        T_cls[s:e] = t_cls.cpu().numpy()

        vout = clip_m.vision_model(pixel_values=pixel_values)
        vp196 = clip_m.visual_projection(clip_m.vision_model.post_layernorm(vout.last_hidden_state[:, 1:, :])).float()
        B_cur = vp196.size(0)
        # Pool 14x14 -> 7x7 spatial patches so shape aligns with Swin 7x7
        vp49 = F.avg_pool2d(vp196.transpose(1, 2).reshape(B_cur, 512, 14, 14), kernel_size=2, stride=2)
        vp49 = F.normalize(vp49.flatten(2).transpose(1, 2), dim=-1)
        vc = F.normalize(clip_m.visual_projection(vout.pooler_output).float(), dim=-1)

        V_patch[s:e] = vp49.cpu().numpy().astype(np.float16)
        V_cls[s:e] = vc.cpu().numpy()

        # Swin-Base
        swin_inp = torch.stack([swin_tf(im) for im in b_imgs]).to(device)
        sf = swin_m.forward_features(swin_inp)  # [B, 7, 7, 1024]
        sc = F.normalize(swin_m.forward_head(sf, pre_logits=True).float(), dim=-1)
        sp = F.normalize(sf.reshape(B_cur, 49, 1024).float(), dim=-1)
        S_patch[s:e] = sp.cpu().numpy().astype(np.float16)
        S_cls[s:e] = sc.cpu().numpy()

        # ViT-Base
        vit_inp = vit_proc(images=b_imgs, return_tensors="pt").to(device)
        vit_cls = F.normalize(vit_m(**vit_inp).last_hidden_state[:, 0, :].float(), dim=-1)
        Vit_cls[s:e] = vit_cls.cpu().numpy()

    for m in (T_tok, T_mask, T_cls, V_patch, V_cls, S_patch, S_cls, Vit_cls, Has_img):
        m.flush()
    print(f"Done {out_dir} ({N} samples, has_img={int(Has_img[:].sum())}) in {time.time()-t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--data_dir", default="./data/pheme")
    ap.add_argument("--out_root", default="./data/pheme/full_v3")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    print(f"Loading PHEME feature extractors onto {device}...")

    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch16", use_safetensors=True).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

    swin_m = timm.create_model("swin_base_patch4_window7_224.ms_in22k_ft_in1k", pretrained=True, num_classes=0).to(device).eval()
    swin_tf = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    vit_proc = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    vit_m = ViTModel.from_pretrained("google/vit-base-patch16-224").to(device).eval()

    models = (clip_m, clip_proc, swin_m, swin_tf, vit_proc, vit_m)
    for sp in ["train", "val", "test"]:
        extract_split(f"{args.data_dir}/pheme_{sp}.csv", f"{args.out_root}/{sp}", device, args.bs, models)


if __name__ == "__main__":
    main()
