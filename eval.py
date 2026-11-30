# -*- coding: utf-8 -*-
"""在测试集上评估 RGB->高光谱模型，输出 NTIRE 标准指标 MRAE/RMSE/SAM/PSNR，并保存可视化。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from train import SpectralNet, ROOT, CUBES, SPLITS
from prepare_data import hyper2rgb


def metrics(pred, gt):
    """pred/gt: (31,H,W) float32, 归一化反射率 [0,1]"""
    eps = 1e-6
    # NTIRE 标准 MRAE: 分母加 0.01 避免 gt≈0 处爆炸
    mrae = np.mean(np.abs(pred - gt) / (gt + 0.01)) * 100
    rmse = np.sqrt(np.mean((pred - gt) ** 2))
    dot = np.sum(pred * gt, axis=0)
    norm = np.linalg.norm(pred, axis=0) * np.linalg.norm(gt, axis=0)
    cos = np.clip(dot / (norm + eps), -1, 1)
    sam_deg = np.mean(np.degrees(np.arccos(cos)))  # 光谱角，度
    psnr = 10 * np.log10(1.0 / (rmse ** 2 + eps))
    return mrae, rmse, sam_deg, psnr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "best.pt"))
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--kaist", action="store_true", help="评估 KAIST 数据集泛化")
    ap.add_argument("--degrade", action="store_true", help="给输入 RGB 加真实退化(噪声/JPEG)测鲁棒性")
    ap.add_argument("--save-vis", default=str(ROOT / "data" / "eval_vis.png"))
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = SpectralNet()
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"checkpoint: {args.ckpt} (epoch {ckpt.get('epoch')}, train-val={ckpt.get('val'):.4f})")

    if args.kaist:
        scenes = sorted(p.stem for p in (ROOT / "data" / "kaist_cubes").glob("*.npy"))
        cube_dir = ROOT / "data" / "kaist_cubes"
    else:
        scenes = json.loads(SPLITS.read_text(encoding="utf-8"))[args.split]
        cube_dir = CUBES
    rows = []
    vis = None
    with torch.no_grad():
        for scene in scenes:
            gt = np.load(cube_dir / f"{scene}.npy") / 65535.0  # (31,512,512) [0,1]
            rgb_u8 = hyper2rgb((gt * 65535).astype(np.float32))
            if args.degrade:
                from train import hyper2jpeg_degrade
                rgb_u8 = hyper2jpeg_degrade((gt * 65535).astype(np.float32))
            rgb_np = rgb_u8.astype(np.float32) / 255.0
            inp = torch.from_numpy(rgb_np[None])
            out = model(inp)[0].numpy().astype(np.float32)  # (31,512,512)
            m = metrics(out, gt)
            rows.append(m)
            print(f"{scene:32s} MRAE={m[0]:6.2f}%  RMSE={m[1]:.4f}  SAM={m[2]:5.2f}deg  PSNR={m[3]:5.2f}dB")
            if vis is None:
                # 三图对比：输入RGB | 真值高光谱合成RGB | 预测高光谱合成RGB
                a = Image.fromarray((inp[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
                b = Image.fromarray(hyper2rgb((gt * 65535).astype(np.float32)).transpose(1, 2, 0))
                c = Image.fromarray(hyper2rgb((out * 65535).astype(np.float32)).transpose(1, 2, 0))
                vis = Image.new("RGB", (a.width * 3 + 20, a.height + 30), "white")
                for i, (im, label) in enumerate([(a, "Input RGB"), (b, "GT -> RGB"), (c, "Pred -> RGB")]):
                    vis.paste(im, (i * (a.width + 10), 30))
                    ImageDraw.Draw(vis).text((i * (a.width + 10) + 5, 8), label, fill="black")

    avg = np.mean(rows, axis=0)
    print("-" * 88)
    print(f"{'AVERAGE':32s} MRAE={avg[0]:6.2f}%  RMSE={avg[1]:.4f}  SAM={avg[2]:5.2f}deg  PSNR={avg[3]:5.2f}dB")
    print("指标说明: MRAE/RMSE/SAM 越小越好, PSNR 越大越好 (NTIRE 光谱重建标准指标)")
    if vis is not None:
        vis.save(args.save_vis)
        print("visualization ->", args.save_vis)


if __name__ == "__main__":
    main()
