"""
extract_ocr_weibo.py
====================
Offline multi-worker OCR extraction + Chinese-CLIP ViT-H-14 encoding for Weibo.
Extracts embedded in-image text across all attached images per post (removing platform
URL watermarks), then encodes aligned OCR text embeddings [N, 1024] + tokens [N, 64, 1024]
+ has_ocr [N] inside data/weibo/full_v3/{train,test}/.
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import cn_clip.clip as clip
from cn_clip.clip import load_from_name

from extract_full_v3_weibo import build_multi_image_lookup

_OCR_ENGINE = None
_OCR_CFG_PATH = None


def _build_single_thread_config():
    import rapidocr_onnxruntime, yaml
    pkg_dir = os.path.dirname(rapidocr_onnxruntime.__file__)
    cfg = yaml.safe_load(open(os.path.join(pkg_dir, "config.yaml"), encoding="utf-8"))
    cfg["Global"]["intra_op_num_threads"] = 1
    cfg["Global"]["inter_op_num_threads"] = 1
    cfg["Global"]["use_cls"] = False
    for sec in ("Det", "Cls", "Rec"):
        if sec in cfg:
            cfg[sec]["intra_op_num_threads"] = 1
            cfg[sec]["inter_op_num_threads"] = 1
            mp = cfg[sec].get("model_path", "")
            if mp and not os.path.isabs(mp):
                cfg[sec]["model_path"] = os.path.join(pkg_dir, mp)
    out_cfg = "/tmp/rapidocr_1t.yaml"
    with open(out_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return out_cfg


def _init_worker(cfg_path):
    global _OCR_ENGINE
    os.environ["OMP_NUM_THREADS"] = "1"
    from rapidocr_onnxruntime import RapidOCR
    _OCR_ENGINE = RapidOCR(config_path=cfg_path)


def _clean_ocr_text(raw_text: str) -> str:
    txt = re.sub(r"https?://\S+|(?:www\.|weibo\.com|t\.cn)/\S+", " ", raw_text, flags=re.IGNORECASE)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _run_ocr_single(img_path: str):
    global _OCR_ENGINE
    try:
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            w, h = im.size
            max_side = max(w, h)
            if max_side > 720:
                scale = 720.0 / max_side
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
            arr = np.array(im)
        res, _ = _OCR_ENGINE(arr)
        if not res:
            return img_path, ""
        # Keep lines with reasonable confidence >= 0.55
        pieces = [r[1].strip() for r in res if len(r) >= 3 and (r[2] is None or float(r[2]) >= 0.55)]
        return img_path, " ".join(pieces)
    except Exception:
        return img_path, ""


def extract_ocr_texts(csv_path, post_to_imgs, workers=24):
    df = pd.read_csv(csv_path)
    base_dir = os.path.dirname(os.path.abspath(csv_path))

    row_imgs = []
    unique_imgs = []
    seen = set()
    for _, row in df.iterrows():
        pid = str(row["post_id"]).strip()
        candidates = list(post_to_imgs.get(pid, []))
        csv_p = str(row.get("image_path", ""))
        if csv_p and "MISSING" not in csv_p:
            norm_p = os.path.normpath(os.path.join(base_dir, csv_p))
            if os.path.exists(norm_p) and norm_p not in candidates:
                candidates.insert(0, norm_p)
        selected = [p for p in candidates[:9] if os.path.exists(p)]
        row_imgs.append(selected)
        for p in selected:
            if p not in seen:
                seen.add(p)
                unique_imgs.append(p)

    print(f"OCR on {len(df)} posts ({len(unique_imgs)} unique images) using {workers} workers...", flush=True)
    cfg_path = _build_single_thread_config()
    img_to_txt = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg_path,)) as ex:
        for path, raw_txt in tqdm(ex.map(_run_ocr_single, unique_imgs, chunksize=8), total=len(unique_imgs)):
            img_to_txt[path] = raw_txt
    print(f"OCR finished in {time.time() - t0:.1f}s", flush=True)

    raw_per_post, clean_per_post = [], []
    for paths in row_imgs:
        raw_joined = " | ".join([img_to_txt.get(p, "") for p in paths if img_to_txt.get(p, "").strip()])
        clean_joined = _clean_ocr_text(raw_joined)
        raw_per_post.append(raw_joined)
        clean_per_post.append(clean_joined)
    non_empty = sum(1 for x in clean_per_post if len(x) >= 2)
    print(f"Non-empty clean OCR posts: {non_empty}/{len(df)} ({non_empty*100.0/len(df):.1f}%)", flush=True)
    return df["post_id"].astype(str).tolist(), raw_per_post, clean_per_post


@torch.no_grad()
def encode_ocr_features(texts, out_dir, clip_model, device, L=64, bs=128):
    N = len(texts)
    D = 1024
    os.makedirs(out_dir, exist_ok=True)
    O_cls = np.lib.format.open_memmap(f"{out_dir}/ocr_text_cls.npy", "w+", np.float32, (N, D))
    O_tok = np.lib.format.open_memmap(f"{out_dir}/ocr_text_tok.npy", "w+", np.float16, (N, L, D))
    O_mask = np.lib.format.open_memmap(f"{out_dir}/ocr_text_mask.npy", "w+", np.bool_, (N, L))
    has_ocr = np.array([1.0 if len(t.strip()) >= 2 else 0.0 for t in texts], dtype=np.float32)
    np.save(f"{out_dir}/has_ocr.npy", has_ocr)

    for s in tqdm(range(0, N, bs), desc=f"Encode OCR {Path(out_dir).name}"):
        e = min(s + bs, N)
        batch_txt = texts[s:e]
        ti = clip.tokenize(batch_txt, context_length=L).to(device)
        mask = (ti != 0).cpu().numpy()

        th = clip_model.bert(ti)[0]
        if isinstance(clip_model.text_projection, torch.Tensor):
            tp = th @ clip_model.text_projection
        else:
            tp = clip_model.text_projection(th)
        tp = F.normalize(tp, dim=-1).float()
        t_cls = F.normalize(clip_model.encode_text(ti).float(), dim=-1)

        # Zero out posts without meaningful OCR text
        flag = torch.tensor(has_ocr[s:e], device=device).view(-1, 1)
        t_cls = t_cls * flag
        tp = tp * flag.unsqueeze(-1)

        O_cls[s:e] = t_cls.cpu().numpy()
        O_tok[s:e] = tp.cpu().numpy().astype(np.float16)
        O_mask[s:e] = mask

    for m in (O_cls, O_tok, O_mask):
        m.flush()
    print(f"Saved OCR caches to {out_dir} (coverage={has_ocr.mean()*100:.1f}%)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--L", type=int, default=64)
    ap.add_argument("--raw_dir", default="./weibo_raw")
    ap.add_argument("--data_dir", default="../data/weibo")
    ap.add_argument("--out_root", default="../data/weibo/full_v3")
    ap.add_argument("--model_dir", default="./checkpoints")
    args = ap.parse_args()

    post_to_imgs = build_multi_image_lookup(args.raw_dir)
    print(f"Multi-image index size: {len(post_to_imgs)}", flush=True)

    splits = [
        ("train", f"{args.data_dir}/weibo_train.csv", f"{args.out_root}/train"),
        ("test", f"{args.data_dir}/weibo_test.csv", f"{args.out_root}/test"),
    ]
    ocr_data = {}
    for split, csv_p, out_d in splits:
        cache_json = Path(out_d) / "ocr_texts.json"
        if cache_json.exists():
            print(f"Loading cached OCR JSON {cache_json}...", flush=True)
            obj = json.loads(cache_json.read_text(encoding="utf-8"))
            ocr_data[split] = (obj["post_ids"], obj["raw"], obj["clean"], out_d)
        else:
            pids, raw_t, clean_t = extract_ocr_texts(csv_p, post_to_imgs, workers=args.workers)
            os.makedirs(out_d, exist_ok=True)
            cache_json.write_text(
                json.dumps({"post_ids": pids, "raw": raw_t, "clean": clean_t}, ensure_ascii=False),
                encoding="utf-8",
            )
            ocr_data[split] = (pids, raw_t, clean_t, out_d)

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    print(f"Loading CN-CLIP ViT-H-14 on {device} for OCR encoding...", flush=True)
    clip_model, _ = load_from_name("ViT-H-14", device=device, download_root=args.model_dir)
    clip_model.eval()
    for split, (_, _, clean_t, out_d) in ocr_data.items():
        encode_ocr_features(clean_t, out_d, clip_model, device, L=args.L)


if __name__ == "__main__":
    main()
