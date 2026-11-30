# -*- coding: utf-8 -*-
"""下载 KAIST 高光谱(31ch 420-720nm), 对齐到 CAVE 400-700nm@10nm, 降采样到 512x512。
输出的 cube 格式与 CAVE 完全一致 (31,H,W) float32 DN [0,65535]，可直接加入训练。"""
import argparse
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image

MIRROR = "https://hf-mirror.com"
REPO = "danaroth/kaist-hyperspectral"
ROOT = Path(__file__).parent
RAW = ROOT / "data" / "kaist_raw"
OUT = ROOT / "data" / "kaist_cubes"


def list_exr():
    url = f"{MIRROR}/api/datasets/{REPO}/tree/main?recursive=true&expand=false"
    with urllib.request.urlopen(url, timeout=60) as r:
        entries = json.load(r)
    return sorted(e["path"] for e in entries if e["path"].endswith("_reflectance.exr"))


def process(path, max_size=512):
    name = Path(path).stem.replace("_reflectance", "")  # scene01
    out = OUT / f"kaist_{name}.npy"
    if out.exists():
        return name, "cached"
    tmp = RAW / Path(path).name
    t0 = time.time()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{MIRROR}/datasets/{REPO}/resolve/main/{path}",
                                        timeout=600) as r:
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
            break
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"download {path}: {e}") from e
            time.sleep(2)
    dl = time.time() - t0

    exr = OpenEXR.File(str(tmp))
    ch = exr.channels()
    bands = [f"w{nm}nm" for nm in range(420, 721, 10)]  # 31
    cube = np.stack([np.array(ch[b].pixels, dtype=np.float32) for b in bands], axis=0)
    # 对齐 CAVE: CAVE 400-700, KAIST 420-720 -> 线性插值重采样到 400-700
    cave_wave = np.arange(400, 701, 10)
    kaist_wave = np.arange(420, 721, 10)
    cube_rs = np.empty((31, max_size, max_size), dtype=np.float32)
    # 在相邻波段间线性插值，把 420-720nm 对齐到 CAVE 的 400-700nm
    for y, w in enumerate(cave_wave):
        if w <= kaist_wave[0]:
            band = cube[0]
        elif w >= kaist_wave[-1]:
            band = cube[-1]
        else:
            k = int((w - 420) // 10)
            alpha = (w - kaist_wave[k]) / 10.0
            band = cube[k] * (1 - alpha) + cube[k + 1] * alpha
        im = Image.fromarray(band, mode="F")
        im = im.resize((max_size, max_size), Image.BILINEAR)
        cube_rs[y] = np.array(im, dtype=np.float32)

    # reflectance -> 伪 DN (与 CAVE 16bit 对齐: 假定 reflectance 1.0 ~ 60000 DN)
    dn = np.clip(cube_rs * 60000, 0, 65535).astype(np.float32)
    np.save(out, dn)
    tmp.unlink(missing_ok=True)
    return name, f"dl={dl:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = list_exr()
    if args.max:
        paths = paths[:args.max]
    print(f"KAIST scenes: {len(paths)}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process, p, args.size): p for p in paths}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                name, info = fut.result()
                print(f"[{i}/{len(paths)}] {name}: {info}", flush=True)
            except Exception as e:
                print(f"[{i}/{len(paths)}] ERROR: {e}", flush=True)
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
