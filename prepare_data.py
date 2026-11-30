# -*- coding: utf-8 -*-
"""下载 CAVE 多光谱数据集（HF 镜像），按 CIE 1931 合成 RGB，并划分 train/val/test。"""
import argparse
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

REPO = "danaroth/cave"
MIRROR = "https://hf-mirror.com"
N_BANDS = 31
BAND_START, BAND_STEP = 400, 10  # CAVE: 400-700nm @10nm

# CIE 1931 2-deg color matching functions, 400-700nm @10nm (31 values each)
# Source: CIE 1931 standard observer (CVRL / Wyman et al. 2013 analytic fit rounded)
CIE_X = np.array([
    0.0143, 0.0435, 0.1344, 0.2839, 0.3483, 0.3362, 0.2908, 0.1954, 0.0956, 0.0320,
    0.0049, 0.0093, 0.0633, 0.1655, 0.2904, 0.4334, 0.5945, 0.7621, 0.9163, 1.0263,
    1.0622, 1.0026, 0.8544, 0.6424, 0.4479, 0.2835, 0.1649, 0.0874, 0.0468, 0.0227, 0.0114,
], dtype=np.float64)
CIE_Y = np.array([
    0.0004, 0.0116, 0.0230, 0.0380, 0.0600, 0.0860, 0.1390, 0.2080, 0.3230, 0.5030,
    0.7100, 0.8620, 0.9540, 0.9950, 0.9950, 0.9500, 0.8700, 0.7600, 0.6500, 0.5300,
    0.4200, 0.3200, 0.2400, 0.1750, 0.1250, 0.0820, 0.0520, 0.0340, 0.0230, 0.0170, 0.0110,
], dtype=np.float64)
CIE_Z = np.array([
    0.0679, 0.2074, 0.6456, 1.3856, 1.7482, 1.4376, 1.0233, 0.7100, 0.3860, 0.1582,
    0.0633, 0.0279, 0.0100, 0.0039, 0.0021, 0.0018, 0.0016, 0.0014, 0.0011, 0.0009,
    0.0007, 0.0006, 0.0004, 0.0003, 0.0002, 0.0002, 0.0001, 0.0001, 0.0000, 0.0000, 0.0000,
], dtype=np.float64)

# sRGB D65 反矩阵 (XYZ->linear RGB), Bradford-adapted
XYZ_TO_RGB = np.array([
    [ 3.2404542, -1.5371385, -0.4985314],
    [-0.9692660,  1.8760108,  0.0415560],
    [ 0.0556434, -0.2040259,  1.0572252],
], dtype=np.float64)


def list_scenes():
    # hf-mirror 的 tree API 只支持 recursive=true；一次拉全量后本地取目录
    url = f"{MIRROR}/api/datasets/{REPO}/tree/main?recursive=true&expand=false"
    with urllib.request.urlopen(url, timeout=60) as r:
        entries = json.load(r)
    dirs = sorted(e["path"] for e in entries
                  if e["type"] == "directory" and e["path"] != "assets")
    return dirs


def download(url, out: Path, retries=3):
    if out.exists() and out.stat().st_size > 1000:
        return
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            if len(data) < 100:
                raise ValueError(f"too small: {len(data)}")
            out.write_bytes(data)
            return
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"download failed: {url}: {e}") from e
            time.sleep(1 + attempt)


def prepare_scene(scene, raw_dir, out_dir, workers=8):
    cube_path = out_dir / f"{scene}.npy"
    if cube_path.exists():
        return scene, "cached"
    scene_dir = raw_dir / scene
    scene_dir.mkdir(parents=True, exist_ok=True)
    # 目录名 balloons_ms，文件名 balloons_ms_01.png（不带第二个 _ms）
    stem = scene[:-3] if scene.endswith("_ms") else scene
    files = [(b, scene_dir / f"{stem}_ms_{b:02d}.png") for b in range(1, N_BANDS + 1)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for b, path in files:
            url = f"{MIRROR}/datasets/{REPO}/resolve/main/{scene}/{stem}_ms_{b:02d}.png"
            futs[ex.submit(download, url, path)] = b
        for fut in as_completed(futs):
            fut.result()
    def read_band(path):
        im = Image.open(path)
        arr = np.asarray(im)
        if arr.ndim == 3:  # RGBA / RGB: 灰度存在 R 通道
            arr = arr[:, :, 0]
            # 8-bit 灰度场景(如 watercolors_ms)左移 8 位还原 16-bit DN
            if im.mode in ("RGBA", "RGB"):
                arr = arr.astype(np.uint32) << 8
        return arr.astype(np.float32)

    cube = np.stack([read_band(path) for _, path in files], axis=0)  # (31, H, W)
    np.save(cube_path, cube)
    return scene, f"{cube.shape}"


def hyper2rgb(cube):
    """(31,H,W) 16-bit DN -> (3,H,W) sRGB uint8，CIE 1931 + D65 白点。"""
    c, h, w = cube.shape
    cmf = np.stack([CIE_X, CIE_Y, CIE_Z])  # (3,31)
    # CAVE 为 16-bit DN，归一化到反射率 [0,1]（满量程 65535）
    refl = np.clip(cube.astype(np.float32) / 65535.0, 0.0, 1.0).reshape(c, -1)
    xyz = cmf @ refl
    # 以 CIE Y 积分归一，使反射率=1 的纯白落在 D65 白点 (Y=1)
    xyz = xyz / CIE_Y.sum()
    rgb_lin = XYZ_TO_RGB @ xyz
    # sRGB gamma
    rgb_lin = np.clip(rgb_lin, 0, 1)
    srgb = np.where(rgb_lin <= 0.0031308,
                    12.92 * rgb_lin,
                    1.055 * np.power(rgb_lin, 1 / 2.4) - 0.055)
    return (np.clip(srgb, 0, 1) * 255).astype(np.uint8).reshape(3, h, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-scenes", type=int, default=0, help="0=all")
    ap.add_argument("--val", type=int, default=4)
    ap.add_argument("--test", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--root", default=str(Path(__file__).parent / "data"))
    args = ap.parse_args()

    root = Path(args.root)
    raw_dir = root / "cave_raw"
    cube_dir = root / "cubes"
    split_dir = root / "splits"
    for d in (raw_dir, cube_dir, split_dir):
        d.mkdir(parents=True, exist_ok=True)

    scenes = list_scenes()
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    print(f"Found {len(scenes)} scenes")

    for i, scene in enumerate(scenes):
        name, info = prepare_scene(scene, raw_dir, cube_dir, args.workers)
        print(f"[{i+1}/{len(scenes)}] {name}: {info}", flush=True)

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(scenes))
    n_test, n_val = args.test, args.val
    splits = {
        "test": [scenes[k] for k in idx[:n_test]],
        "val": [scenes[k] for k in idx[n_test:n_test + n_val]],
        "train": [scenes[k] for k in idx[n_test + n_val:]],
    }
    (split_dir / "split.json").write_text(
        json.dumps(splits, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Splits:", json.dumps({k: len(v) for k, v in splits.items()}))

    # 预览：合成 RGB 保存
    preview = Path(__file__).parent / "data" / "preview_rgb.png"
    cube = np.load(cube_dir / f"{scenes[0]}.npy")
    rgb = hyper2rgb(cube).transpose(1, 2, 0)
    Image.fromarray(rgb).save(preview)
    print("Preview saved:", preview)


if __name__ == "__main__":
    main()
