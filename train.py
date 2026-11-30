# -*- coding: utf-8 -*-
"""RGB -> 高光谱(31 bands) 训练程序。
自动检测 CUDA: 有 GPU 用 bf16 AMP 全速训练；无 GPU 用 CPU 小步冒烟。
数据集: CAVE (danaroth/cave, 经 prepare_data.py 下载并合成 RGB)。
用法:
    python train.py --smoke                 # CPU 冒烟 (几十秒)
    python train.py --epochs 100 --batch 8  # 正式训练 (需 CUDA)
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from prepare_data import hyper2rgb

try:
    import cv2  # JPEG 压缩退化需要
except ImportError:
    cv2 = None


def hyper2jpeg_degrade(cube):
    """CIE 合成 RGB 后叠加真实相机退化: 亮度/色温/高斯噪声/JPEG压缩。"""
    rgb = hyper2rgb(cube)  # (3,p,p) uint8
    if cv2 is None:
        return rgb
    f = rgb.astype(np.float32).transpose(1, 2, 0) / 255.0  # (p,p,3)
    # 随机曝光
    f *= random.uniform(0.8, 1.2)
    # 随机色温 (通道增益)
    f *= np.array([random.uniform(0.92, 1.08),
                   random.uniform(0.96, 1.04),
                   random.uniform(0.90, 1.10)], dtype=np.float32)[None, None, :]
    f = np.clip(f, 0, 1)
    # 高斯噪声 (模拟传感器读出噪声)
    sigma = random.uniform(0.002, 0.015)
    f += np.random.default_rng().normal(0, sigma, f.shape).astype(np.float32)
    f = np.clip(f, 0, 1)
    # 随机 JPEG 压缩 (质量 60-95)
    q = random.randint(60, 95)
    bgr = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        rgb = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        rgb = rgb.transpose(2, 0, 1)  # 回到 (3,p,p)
    return rgb


ROOT = Path(__file__).parent
DATA = ROOT / "data"
CUBES = DATA / "cubes"
SPLITS = DATA / "splits" / "split.json"
N_BANDS = 31


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SpectralDataset(Dataset):
    """按 split 加载 cube；每场景用网格 patch 完整覆盖整幅图，CIE 合成 RGB 作为输入。"""

    def __init__(self, scenes, patch=128, augment=True, patches_per_scene=16, cache=True):
        self.scenes = scenes
        self.patch = patch
        self.augment = augment
        self.pps = patches_per_scene
        self.grid = max(1, math.ceil(math.sqrt(self.pps)))
        self.cubes = {}
        if cache:
            for s in scenes:
                path = CUBES / f"{s}.npy"
                if not path.exists():
                    path = ROOT / "data" / "kaist_cubes" / f"{s}.npy"
                self.cubes[s] = np.load(path)  # (31,H,W) float32 DN

    def __len__(self):
        return len(self.scenes) * self.pps

    def __getitem__(self, idx):
        scene = self.scenes[idx // self.pps]
        cell = idx % self.pps
        cube = self.cubes[scene]  # (31,H,W) DN
        _, h, w = cube.shape
        p = self.patch
        gy, gx = divmod(cell, self.grid)
        if self.grid == 1:
            y = random.randint(0, h - p)
            x = random.randint(0, w - p)
        else:
            step_y = (h - p) / (self.grid - 1)
            step_x = (w - p) / (self.grid - 1)
            yf = gy * step_y
            xf = gx * step_x
            if self.augment:
                jitter = min(int(step_y * 0.3), 24)
                yf += random.randint(-jitter, jitter)
                xf += random.randint(-jitter, jitter)
            y = int(round(np.clip(yf, 0, h - p)))
            x = int(round(np.clip(xf, 0, w - p)))
        crop = cube[:, y:y + p, x:x + p].copy()  # (31,p,p)

        if self.augment:
            if random.random() < 0.5:
                crop = crop[:, :, ::-1]
            if random.random() < 0.5:
                crop = crop[:, ::-1, :]

        rgb_u8 = hyper2jpeg_degrade(crop) if self.augment else hyper2rgb(crop)
        rgb = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0)
        hs = torch.from_numpy(np.clip(crop / 65535.0, 0, 1).astype(np.float32))
        return rgb, hs


class SpectralNet(nn.Module):
    """轻量多尺度残差光谱重建 CNN（约 0.4M 参数）。"""

    def __init__(self, base=32):
        super().__init__()
        self.head = nn.Conv2d(3, base, 3, padding=1)
        self.b1 = ResidualBlock(base)
        self.b2 = ResidualBlock(base)
        self.down = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.b3 = ResidualBlock(base * 2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.proj = nn.Conv2d(base * 2, base, 1)
        self.b4 = ResidualBlock(base)
        self.tail = nn.Conv2d(base, N_BANDS, 3, padding=1)

    def forward(self, x):
        h = F.relu(self.head(x))
        h = self.b1(h)
        h = self.b2(h)
        d = self.b3(self.down(h))
        h = h + self.proj(self.up(d))
        h = self.b4(h)
        return torch.sigmoid(self.tail(h))  # (B,31,H,W) in [0,1]


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.norm = nn.BatchNorm2d(c)

    def forward(self, x):
        h = F.relu(self.norm(self.conv1(x)))
        return x + self.conv2(h)


def sam_loss(pred, target, eps=1e-6):
    """光谱角 (弧度)，逐像素再平均。"""
    p = F.normalize(pred, dim=1, eps=eps)
    t = F.normalize(target, dim=1, eps=eps)
    cos = (p * t).sum(dim=1).clamp(-1, 1)
    return torch.acos(cos).mean()


def sanity_check(dl, device):
    """冒烟：一个 batch 前向 + 反向 + 损失，确认 GPU/AMP 与梯度链路。"""
    rgb, hs = next(iter(dl))
    rgb, hs = rgb.to(device), hs.to(device)
    model = SpectralNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if amp else torch.autocast(device_type="cpu", enabled=False))
    with ctx:
        out = model(rgb)
        loss = F.l1_loss(out, hs) + 0.1 * sam_loss(out, hs)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    print(f"[sanity] out={tuple(out.shape)} loss={loss.item():.4f} device={device} amp={amp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=0, help="训练总时长上限(小时)，0=不限；用于保证 24h 内完成")
    ap.add_argument("--patience", type=int, default=30, help="早停: 验证 loss 连续 N epoch 不改善则停止, 0=不用")
    ap.add_argument("--min-delta", type=float, default=1e-4, help="早停改善阈值")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--pps", type=int, default=16, help="每场景每 epoch 的 patch 数(网格覆盖)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="冒烟测试: 2场景/2epoch/小patch")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    set_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用；请去掉 --device cuda 或在有 GPU 的机器运行。")
    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else "cpu")
    print(f"device = {device}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0),
              "VRAM(GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))

    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    # 混入 KAIST 额外训练数据 (仅 train/val，test 保持纯 CAVE 便于对比)
    kaist_dir = ROOT / "data" / "kaist_cubes"
    kaist_scenes = sorted(p.stem for p in kaist_dir.glob("*.npy")) if kaist_dir.exists() else []
    if kaist_scenes:
        n_val_kaist = max(1, len(kaist_scenes) // 10)
        splits["train"] = splits["train"] + kaist_scenes[:-n_val_kaist]
        splits["val"] = splits["val"] + kaist_scenes[-n_val_kaist:]
        print(f"mixed {len(kaist_scenes)} KAIST scenes "
              f"({len(kaist_scenes)-n_val_kaist} train, {n_val_kaist} val)")
    if args.smoke:
        splits = {"train": splits["train"][:2] or splits["val"][:2],
                  "val": splits["val"][:1]}
        args.epochs, args.batch, args.patch, args.pps = 2, 2, 64, 2

    tr = SpectralDataset(splits["train"], patch=args.patch, augment=True,
                         patches_per_scene=args.pps)
    va = SpectralDataset(splits["val"], patch=args.patch, augment=False,
                         patches_per_scene=4)
    nw = 0 if device.type == "cpu" else 4
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=nw, drop_last=True)
    dl_va = DataLoader(va, batch_size=1, shuffle=False, num_workers=0)
    print(f"train patches/epoch = {len(tr)} (scenes={len(splits['train'])} × pps={args.pps})")

    sanity_check(dl_tr, device)

    model = SpectralNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ckpt = ROOT / "checkpoints"
    ckpt.mkdir(exist_ok=True)

    best = float("inf")
    bad_epochs = 0
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        if args.max_hours and (time.time() - t_start) / 3600 >= args.max_hours:
            print(f"time limit reached ({args.max_hours}h); stopping at epoch {ep-1}")
            break
        model.train()
        t0 = time.time()
        tot = 0.0
        for rgb, hs in dl_tr:
            rgb, hs = rgb.to(device), hs.to(device)
            opt.zero_grad(set_to_none=True)
            ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                   if amp else torch.autocast(device_type="cpu", enabled=False))
            with ctx:
                out = model(rgb)
                loss = F.l1_loss(out, hs) + 0.1 * sam_loss(out, hs)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        train_loss = tot / max(1, len(dl_tr))

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for rgb, hs in dl_va:
                rgb, hs = rgb.to(device), hs.to(device)
                ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                       if amp else torch.autocast(device_type="cpu", enabled=False))
                with ctx:
                    out = model(rgb)
                    vl += (F.l1_loss(out, hs) + 0.1 * sam_loss(out, hs)).item()
        val_loss = vl / max(1, len(dl_va))
        print(f"epoch {ep:3d}/{args.epochs}  train={train_loss:.4f}  val={val_loss:.4f}"
              f"  lr={sched.get_last_lr()[0]:.2e}  {time.time()-t0:.1f}s", flush=True)

        if val_loss < best - args.min_delta:
            best = val_loss
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val": best},
                       ckpt / "best.pt")
        else:
            bad_epochs += 1
            if args.patience and bad_epochs >= args.patience:
                print(f"early stop: val loss no improvement for {bad_epochs} epochs "
                      f"(best={best:.4f} @ epoch {ep - bad_epochs})")
                break
    print(f"done. best val={best:.4f}, checkpoint -> {ckpt / 'best.pt'}")


if __name__ == "__main__":
    main()
