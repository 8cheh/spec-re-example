# -*- coding: utf-8 -*-
"""RGB -> 高光谱 交互式控制台（Gradio）。

启动：
    python app.py
然后浏览器打开终端打印的地址（默认 http://127.0.0.1:7860）。
"""
import io
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from PIL import Image
import gradio as gr

from inference import predict, cube_to_dn, WAVELENGTHS
from prepare_data import hyper2rgb

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def make_preview(cube):
    """把 31 波段立方体转回 RGB 预览 (放大到便于查看)。"""
    dn = cube_to_dn(cube)
    rgb = hyper2rgb(dn)  # (3,H,W) uint8
    return Image.fromarray(rgb.transpose(1, 2, 0))


def make_false_color(cube):
    """假彩色合成：近红外(690nm)/红(550nm)/绿(450nm) -> R/G/B。"""
    dn = cube_to_dn(cube)
    r = dn[29]  # 690nm
    g = dn[15]  # 550nm
    b = dn[5]   # 450nm

    def norm(x):
        lo, hi = np.percentile(x, 2), np.percentile(x, 98)
        return np.clip((x - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)

    return Image.fromarray(np.stack([norm(r), norm(g), norm(b)], axis=-1))


def make_band_image(cube, band_idx):
    """单个波段的灰度图。"""
    dn = cube_to_dn(cube)
    band = dn[band_idx]
    lo, hi = np.percentile(band, 2), np.percentile(band, 98)
    g = np.clip((band - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(g)


def make_spectrum(cube, x, y):
    """点击位置的光谱曲线。"""
    h, w = cube.shape[1], cube.shape[2]
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))
    sig = cube[:, y, x]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(WAVELENGTHS, sig, marker="o", markersize=3, color="#d62728")
    ax.fill_between(WAVELENGTHS, sig, alpha=0.15, color="#d62728")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title(f"Pixel ({x}, {y}) spectrum")
    ax.grid(alpha=0.3)
    ax.set_xticks(np.arange(400, 701, 20))
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


_state = {}  # 保存最近一次的 cube，供波段/光谱/下载使用


def process(image):
    t0 = time.time()
    cube = predict(image)  # (31,H,W)
    _state["cube"] = cube
    rgb_preview = make_preview(cube)
    false_color = make_false_color(cube)
    npy_path = OUT_DIR / "hyperspectral.npy"
    tif_path = OUT_DIR / "hyperspectral_31band.tif"
    np.save(npy_path, cube_to_dn(cube))
    tifffile.imwrite(tif_path, cube_to_dn(cube), photometric="minisblack",
                     metadata={"axes": "CYX"})
    dt = time.time() - t0
    info = (f"完成 ✓  输出 31 波段 · {cube.shape[2]}×{cube.shape[1]} px · "
            f"400–700nm@10nm · 耗时 {dt:.1f}s")
    return rgb_preview, false_color, info, str(npy_path), str(tif_path)


def update_band(band_idx):
    if "cube" not in _state:
        return None
    return make_band_image(_state["cube"], int(band_idx))


def on_click(evt: gr.SelectData):
    if "cube" not in _state:
        return None
    x, y = evt.index
    return make_spectrum(_state["cube"], x, y)


with gr.Blocks(title="RGB → 高光谱控制台") as demo:
    gr.Markdown("# RGB → 高光谱（31 波段）转换控制台\n"
                "上传一张 RGB 图片，模型重建 400–700nm、10nm 间隔的 31 波段高光谱立方体。"
                "本机 CPU 推理，512×512 图片约数秒。")

    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="上传 RGB 图片", type="pil")
            run_btn = gr.Button("转换为高光谱", variant="primary", size="lg")
            info = gr.Textbox(label="状态", interactive=False)
            gr.Markdown("**下载结果**")
            npy_file = gr.File(label="下载 .npy")
            tif_file = gr.File(label="下载 31 波段 TIFF")
        with gr.Column(scale=1):
            out_rgb = gr.Image(label="重建光谱合成的 RGB（应接近输入）")
            out_false = gr.Image(label="假彩色（690/550/450nm → R/G/B）")

    with gr.Accordion("高光谱浏览器", open=False):
        gr.Markdown("滑动查看各波段；点击波段图上的任意像素查看其光谱曲线。")
        with gr.Row():
            band_slider = gr.Slider(0, 30, value=15, step=1,
                                    label="波段（0=400nm … 30=700nm）")
            band_img = gr.Image(label="单波段灰度图", interactive=False)
        spectrum = gr.Image(label="点击像素的光谱曲线", interactive=False)
        band_img.select(on_click, outputs=spectrum)

    band_slider.change(update_band, inputs=band_slider, outputs=band_img)
    run_btn.click(process, inputs=inp,
                  outputs=[out_rgb, out_false, info, npy_file, tif_file])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
