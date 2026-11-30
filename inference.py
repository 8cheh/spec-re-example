# -*- coding: utf-8 -*-
"""推理核心：加载训练好的权重，把 RGB 图像转成 31 波段高光谱立方体。

与界面解耦，可单独测试：
    python inference.py --image data/preview_rgb.png --out data/pred.npy
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train import SpectralNet, ROOT

WAVELENGTHS = np.arange(400, 701, 10)  # CAVE 31 波段中心波长 (nm)
CKPT = ROOT / "checkpoints" / "best.pt"

_model = None
_device = None


def load_model(ckpt_path=CKPT):
    """单例加载模型（避免每次请求重新读权重）。"""
    global _model, _device
    if _model is not None:
        return _model, _device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SpectralNet()
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    _model, _device = model, device
    print(f"[inference] loaded {ckpt_path.name} "
          f"(epoch {checkpoint.get('epoch')}, val={checkpoint.get('val'):.4f}) on {device}")
    return model, device


def preprocess(image):
    """PIL/Numpy RGB -> 归一化 tensor (1,3,H,W)。尺寸调整为 8 的倍数。"""
    if isinstance(image, Image.Image):
        img = image.convert("RGB")
    else:
        img = Image.fromarray(np.asarray(image)).convert("RGB")
    w, h = img.size
    # 下采样到合理尺寸以控制 CPU 推理耗时（最长边 <= 512），并取 8 的倍数
    scale = min(1.0, 512 / max(w, h))
    nw = max(8, int(round(w * scale / 8)) * 8)
    nh = max(8, int(round(h * scale / 8)) * 8)
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # (H,W,3)
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)[None]).contiguous()
    return tensor


def predict(image, tile=256, overlap=32):
    """RGB -> 高光谱 (31,H,W) float32 归一化反射率。大图分块推理避免内存峰值。"""
    model, device = load_model()
    x = preprocess(image)  # (1,3,H,W)
    _, _, h, w = x.shape
    out = np.zeros((31, h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)

    step = tile - overlap
    with torch.no_grad():
        for y in range(0, h, step):
            for xx in range(0, w, step):
                y2, x2 = min(y + tile, h), min(xx + tile, w)
                patch = x[:, :, y:y2, xx:x2].to(device)
                pred = model(patch)[0].cpu().numpy()  # (31,hh,ww)
                # 边缘渐变权重，拼接更平滑
                ph, pw = pred.shape[1], pred.shape[2]
                wy = np.hanning(ph) if ph > 1 else np.ones(ph)
                wx = np.hanning(pw) if pw > 1 else np.ones(pw)
                wgt = wy[:, None] * wx[None, :]
                out[:, y:y2, xx:x2] += pred * wgt[None]
                weight[y:y2, xx:x2] += wgt
    out /= np.maximum(weight[None], 1e-6)
    return np.clip(out, 0, 1)


def cube_to_dn(cube):
    """归一化反射率 -> 16-bit DN (与训练数据同量纲)。"""
    return np.clip(cube * 65535, 0, 65535).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="pred.npy")
    args = ap.parse_args()
    img = Image.open(args.image)
    cube = predict(img)
    np.save(args.out, cube)
    print(f"[inference] input={img.size} -> cube={cube.shape}, saved {args.out}")


if __name__ == "__main__":
    main()
