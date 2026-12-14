"""
extract_ocr_pheme.py
====================
Offline 64-worker RapidOCR + OpenAI CLIP ViT-B/16 encoding for PHEME
(train=3,889, val=556, test=1,112). Saves ocr_text_cls.npy [N, 512],
ocr_text_tok.npy [N, 48, 512], ocr_text_mask.npy [N, 48], and has_ocr.npy [N]
inside data/pheme/full_v3/{train,val,test}/.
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
from transformers import CLIPModel, CLIPProcessor

_OCR_ENGINE = None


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
    out_cfg = "/tmp/rapidocr_pheme_1t.yaml"
    with open(out_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return out_cfg


def _init_worker(cfg_path):
    global _OCR_ENGINE
    os.environ["OMP_NUM_THREADS"] = "1"
    from rapidocr_onnxruntime import RapidOCR
    _OCR_ENGINE = RapidOCR(config_path=cfg_path)


def _clean_ocr_text(raw_text: str) -> str:
    txt = re.sub(r"https?://\S+|(?:www\.|t\.co|pic\.twitter\.com)/\S+", " ", raw_text, flags=re.IGNORECASE)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _run_ocr_single(img_path: str):
    global _OCR_ENGINE
    if not img_path or not os.path.exists(img_path):
        return img_path, ""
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
        pieces = [r[1].strip() for r in res if len(r) >= 3 and (r[2] is None or float(r[2]) >= 0.55)]
        return img_path, " ".join(pieces)
    except Exception:
        return img_path, ""


def extract_ocr_texts(csv_path, workers=48):
    df = pd.read_csv(csv_path)
    paths = df["media_url"].fillna("").astype(str).tolist()
    valid_unique = list(dict.fromkeys([p for p in paths if p and os.path.exists(p)]))
    print(f"OCR on {Path(csv_path).name}: {len(valid_unique)}/{len(df)} images using {workers} workers...", flush=True)
    cfg_path = _build_single_thread_config()
    img_to_txt = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg_path,)) as ex:
        for path, raw_txt in tqdm(ex.map(_run_ocr_single, valid_unique, chunksize=8), total=len(valid_unique)):
            img_to_txt[path] = raw_txt
    print(f"OCR finished in {time.time() - t0:.1f}s", flush=True)

    raw_list = [img_to_txt.get(p, "") if p else "" for p in paths]
    clean_list = [_clean_ocr_text(x) for x in raw_list]
    non_empty = sum(1 for x in clean_list if len(x) >= 2)
    print(f"Non-empty clean OCR posts: {non_empty}/{len(df)} ({non_empty*100.0/len(df):.1f}%)", flush=True)
    return df["tweet_id"].astype(str).tolist(), raw_list, clean_list


@torch.no_grad()
def encode_ocr_pheme(texts, out_dir, clip_m, clip_proc, device, L=48, bs=128):
    N = len(texts)
    D = 512
    os.makedirs(out_dir, exist_ok=True)
    O_cls = np.lib.format.open_memmap(f"{out_dir}/ocr_text_cls.npy", "w+", np.float32, (N, D))
    O_tok = np.lib.format.open_memmap(f"{out_dir}/ocr_text_tok.npy", "w+", np.float16, (N, L, D))
    O_mask = np.lib.format.open_memmap(f"{out_dir}/ocr_text_mask.npy", "w+", np.bool_, (N, L))
    has_ocr = np.array([1.0 if len(t.strip()) >= 2 else 0.0 for t in texts], dtype=np.float32)
    np.save(f"{out_dir}/has_ocr.npy", has_ocr)

    for s in tqdm(range(0, N, bs), desc=f"Encode PHEME OCR {Path(out_dir).name}"):
        e = min(s + bs, N)
        inp = clip_proc(
            text=texts[s:e],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=L,
        )
        input_ids = inp["input_ids"].to(device)
        attn_mask = inp["attention_mask"].to(device)
        tout = clip_m.text_model(input_ids=input_ids, attention_mask=attn_mask)
        t_seq = F.normalize(clip_m.text_projection(tout.last_hidden_state).float(), dim=-1)
        t_cls = F.normalize(clip_m.text_projection(tout.pooler_output).float(), dim=-1)

        flag = torch.tensor(has_ocr[s:e], device=device).view(-1, 1)
        t_cls = t_cls * flag
        t_seq = t_seq * flag.unsqueeze(-1)

        O_cls[s:e] = t_cls.cpu().numpy()
        O_tok[s:e] = t_seq.cpu().numpy().astype(np.float16)
        O_mask[s:e] = attn_mask.bool().cpu().numpy()

    for m in (O_cls, O_tok, O_mask):
        m.flush()
    print(f"Saved PHEME OCR caches to {out_dir} (coverage={has_ocr.mean()*100:.1f}%)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--L", type=int, default=48)
    ap.add_argument("--data_dir", default="../data/pheme")
    ap.add_argument("--out_root", default="../data/pheme/full_v3")
    ap.add_argument("--clip_model_name", default="openai/clip-vit-base-patch16")
    args = ap.parse_args()

    ocr_data = {}
    for sp in ("train", "val", "test"):
        csv_p = f"{args.data_dir}/pheme_{sp}.csv"
        out_d = f"{args.out_root}/{sp}"
        cache_json = Path(out_d) / "ocr_texts.json"
        if cache_json.exists():
            obj = json.loads(cache_json.read_text(encoding="utf-8"))
            ocr_data[sp] = (obj["tweet_ids"], obj["raw"], obj["clean"], out_d)
        else:
            tids, raw_t, clean_t = extract_ocr_texts(csv_p, workers=args.workers)
            os.makedirs(out_d, exist_ok=True)
            cache_json.write_text(
                json.dumps({"tweet_ids": tids, "raw": raw_t, "clean": clean_t}, ensure_ascii=False),
                encoding="utf-8",
            )
            ocr_data[sp] = (tids, raw_t, clean_t, out_d)

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
    print(f"Loading OpenAI CLIP ViT-B/16 onto {device} for PHEME OCR encoding...", flush=True)
    clip_m = CLIPModel.from_pretrained(args.clip_model_name, use_safetensors=True).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(args.clip_model_name)
    for sp, (_, _, clean_t, out_d) in ocr_data.items():
        encode_ocr_pheme(clean_t, out_d, clip_m, clip_proc, device, L=args.L)


if __name__ == "__main__":
    main()
