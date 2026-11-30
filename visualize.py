# -*- coding: utf-8 -*-
"""训练完成后生成综合可视化: 多场景 RGB 对比 + 光谱曲线 + 误差热图。"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from train import SpectralNet, ROOT, CUBES, SPLITS
from prepare_data import hyper2rgb

WAVES = np.arange(400, 701, 10)  # CAVE 波长


def to_img(arr_u8):
    return Image.fromarray(arr_u8.transpose(1, 2, 0))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "best.pt"))
    ap.add_argument("--out", default=str(ROOT / "data" / "final_vis.png"))
    ap.add_argument("--n", type=int, default=4, help="展示场景数")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = SpectralNet()
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"checkpoint epoch {ckpt.get('epoch')}, val={ckpt.get('val'):.4f}")

    scenes = json.loads(SPLITS.read_text(encoding="utf-8"))["test"][:args.n]
    cell, gap, header = 300, 12, 26
    rows = len(scenes)
    canvas = Image.new("RGB", (cell * 4 + gap * 5, (cell + header) * rows + gap), "white")
    draw = ImageDraw.Draw(canvas)

    with torch.no_grad():
        for i, scene in enumerate(scenes):
            gt = np.load(CUBES / f"{scene}.npy") / 65535.0
            rgb_u8 = hyper2rgb((gt * 65535).astype(np.float32))
            inp = torch.from_numpy(rgb_u8.astype(np.float32)[None] / 255.0)
            out = model(inp)[0].numpy().astype(np.float32)

            pred_u8 = hyper2rgb((out * 65535).astype(np.float32))
            mrae = np.mean(np.abs(out - gt) / (gt + 0.01)) * 100
            sam = np.mean(np.degrees(np.arccos(
                np.clip((out * gt).sum(0) / (np.linalg.norm(out, axis=0) *
                        np.linalg.norm(gt, axis=0) + 1e-6), -1, 1))))

            # 误差热图 (MRAE per pixel)
            err = np.mean(np.abs(out - gt) / (gt + 0.01), axis=0)
            err = np.clip(err / np.percentile(err, 95), 0, 1)
            heat = np.zeros((*err.shape, 3), dtype=np.uint8)
            heat[..., 0] = (err * 255).astype(np.uint8)       # R
            heat[..., 2] = ((1 - err) * 255).astype(np.uint8) # B

            imgs = [to_img(rgb_u8), to_img(hyper2rgb((gt * 65535).astype(np.float32))),
                    to_img(pred_u8), Image.fromarray(heat).resize((cell, cell))]
            labels = ["Input RGB", "GT -> RGB", "Pred -> RGB", "Error map"]
            y = i * (cell + header) + gap
            for j, (im, lab) in enumerate(zip(imgs, labels)):
                x = gap + j * (cell + gap)
                canvas.paste(im.resize((cell, cell)), (x, y + header))
                draw.text((x + 4, y + 6), f"{scene}  {lab}" if j == 0 else lab,
                          fill="black")
            draw.text((gap + 3 * (cell + gap) + 4, y + header + cell - 18),
                      f"MRAE {mrae:.1f}%", fill="white")
            print(f"{scene}: MRAE={mrae:.2f}% SAM={sam:.2f}deg")

    canvas.save(args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
