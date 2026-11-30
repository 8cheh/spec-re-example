# spec-re-example

**RGB → 高光谱（31 波段）重建的可复现基线工程**

从一张普通 RGB 图片重建 400–700 nm、10 nm 间隔的 31 波段高光谱立方体。包含完整的数据准备、训练、评估、推理与交互式控制台，全部可在一台普通笔记本的 CPU 上跑完。

<p align="center">
  <img src="docs/comparison.png" width="900" alt="重建结果对比：输入 RGB / 真值 / 预测 / 误差热图">
</p>

---

## 目录

- [这是什么](#这是什么)
- [快速开始](#快速开始)
- [数据集](#数据集)
- [方法](#方法)
- [实验结果](#实验结果)
- [交互式控制台](#交互式控制台)
- [项目结构](#项目结构)
- [复现细节](#复现细节)
- [局限与诚实说明](#局限与诚实说明)
- [引用与致谢](#引用与致谢)
- [许可](#许可)

---

## 这是什么

高光谱相机能同时获取几十上百个波段的图像，但昂贵、笨重、需要长曝光。一个自然的想法是：**用便宜的 RGB 相机拍一张，靠算法"猜"出缺失的光谱信息**。

本项目是一个**最小可运行、可复现的基线**：

| 项目 | 说明 |
|---|---|
| 输入 | RGB 图像（3 通道） |
| 输出 | 31 波段高光谱立方体 `(31, H, W)`，400–700 nm @ 10 nm |
| 模型 | 轻量多尺度残差 CNN，**160,095 参数** |
| 训练数据 | CAVE 32 场景 + KAIST 30 场景 |
| 训练耗时 | CPU 约 2.3 小时（早停于 epoch 137） |
| 推理速度 | CPU 512×512 约 **0.6 秒** |

它的定位是**学习与复现工程**，不是 SOTA 研究。诚实的能力边界见[局限](#局限与诚实说明)。

---

## 快速开始

### 环境

```bash
git clone https://github.com/8cheh/spec-re-example.git
cd spec-re-example
pip install -r requirements.txt
```

> CUDA 用户建议装对应版本的 PyTorch，例如 RTX 50 系列（Blackwell sm_120）需要 cu128：
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu128
> ```

### 1. 准备数据

```bash
python prepare_data.py     # 下载 CAVE（约 32 场景）→ data/cubes/*.npy
python add_kaist.py        # 下载 KAIST（30 场景）→ data/kaist_cubes/*.npy（可选）
```

两个脚本都通过 HuggingFace 镜像 `hf-mirror.com` 下载（原始官网部分已失效）。数据总量约 2.6 GB，**不进 Git**。

### 2. 训练

```bash
# 冒烟测试：几秒内验证前向/反向/损失/保存全链路
python train.py --smoke

# 完整训练（本机 CPU 实测约 60 秒/epoch）
python train.py --epochs 300 --batch 8 --patch 128 --pps 16 --patience 40 --max-hours 20
```

关键参数：

| 参数 | 含义 |
|---|---|
| `--pps 16` | 每场景每 epoch 采 16 个 patch（4×4 网格覆盖整图），避免只裁一块导致过拟合 |
| `--patience 40` | 验证 loss 连续 40 epoch 不改善则早停 |
| `--max-hours 20` | 硬性时间上限，到点保存最佳权重并退出 |

### 3. 评估

```bash
python eval.py --split test              # CAVE 测试集
python eval.py --split test --degrade    # 加真实退化后的鲁棒性
python eval.py --kaist                   # KAIST 跨域泛化
```

### 4. 可视化

```bash
python visualize.py --out data/final_summary_vis.png
```

### 5. 启动控制台

```bash
python app.py
# 浏览器打开 http://127.0.0.1:7860
```

---

## 数据集

| 数据集 | 场景数 | 波段 | 分辨率 | 获取方式 |
|---|---|---|---|---|
| **CAVE**（哥伦比亚大学） | 32 | 31 波段 400–700 nm @10 nm | 512×512, 16-bit | `prepare_data.py`，镜像 [danaroth/cave](https://hf-mirror.com/datasets/danaroth/cave) |
| **KAIST**（VCLAB, SIGGRAPH Asia 2017） | 30 | 31 波段 420–720 nm @ 10 nm | 3376×2704 反射率 | `add_kaist.py`，镜像 [danaroth/kaist-hyperspectral](https://hf-mirror.com/datasets/danaroth/kaist-hyperspectral) |

**关键处理：RGB 是合成的，不是数据集自带的。**

CAVE 附带的 RGB 只是伪彩色显示图，直接拿来训练等于教模型拟合一个错误的映射。本项目用 **CIE 1931 色彩匹配函数 + D65 白点** 从 31 波段光谱正向合成 RGB：

```
光谱反射率 (31)  ──CIE 1931 CMF──▶  XYZ  ──D65 归一化──▶  sRGB（含 gamma）
```

这样输入 RGB 与真值光谱在物理上一致，模型学到的才是"逆成像"而不是"猜伪彩图"。

**数据划分**：场景级划分，**24 train / 4 val / 4 test**（CAVE），避免同一场景的 patch 同时出现在训练和测试中造成泄漏。混入 KAIST 后为 **51 train / 7 val / 4 test**，测试集始终保持**纯 CAVE** 以便对比。

---

## 方法

### 模型

```
输入 RGB (3,H,W)
   │
   ├─ head: Conv3×3 ──▶ 32ch
   ├─ ResBlock × 2                      (全分辨率)
   ├─ down: Conv stride2 ──▶ 64ch
   ├─ ResBlock × 1                      (半分辨率)
   ├─ up: bilinear ×2 ──▶ 32ch ─┐
   ├─ 残差相加 ◀─────────────────┘
   ├─ ResBlock × 1
   └─ tail: Conv3×3 ──▶ 31ch ──▶ sigmoid ──▶ (31,H,W) ∈ [0,1]
```

全卷积结构，可处理任意尺寸（8 的倍数）。多尺度设计让模型同时看到局部纹理和较大范围的空间上下文。

### 损失

```
L = L1(pred, gt) + 0.1 · SAM(pred, gt)
```

- **L1**：逐波段强度拟合
- **SAM**（Spectral Angle Mapper）：光谱向量夹角，直接优化"光谱形状"而不受亮度影响

### 训练增强（鲁棒性关键）

真实手机/相机拍的照片不是理想 RGB，所以训练时对输入施加退化模拟：

- 随机曝光 ±20%
- 随机色温（逐通道增益 0.90–1.10）
- 高斯噪声 σ ∈ [0.002, 0.015]
- JPEG 压缩（质量 60–95）

这一步让模型不至于只在"完美的合成 RGB"上有效。

---

## 实验结果

所有指标在**测试集**上计算。MRAE/RMSE/SAM **越小越好**，PSNR **越大越好**。

| 测试条件 | MRAE ↓ | RMSE ↓ | SAM ↓ | PSNR ↑ |
|---|---|---|---|---|
| CAVE 测试集（理想 RGB） | 17.31% | 0.0679 | 12.22° | 24.53 dB |
| CAVE 测试集（加退化 RGB） | 20.17% | 0.0780 | **12.13°** | 23.35 dB |
| **KAIST 30 场景（跨域）** | **8.12%** | 0.0410 | **2.19°** | 28.00 dB |

<p align="center">
  <img src="docs/robustness.png" width="860" alt="退化输入下的重建结果">
  <br><em>输入加噪声与 JPEG 压缩后的重建结果</em>
</p>

### 两个值得注意的现象

**1. 退化输入下 SAM 几乎不变（12.22° → 12.13°）**

加噪和压缩让 MRAE 变差（17.31% → 20.17%），但光谱角几乎不动。说明模型对**光谱形状**的估计是稳的，损失主要体现在绝对强度上。这是退化增强真正起作用的地方。

**2. 跨域泛化 SAM 仅 2.19°**

在完全没参与训练的 KAIST 数据集上，光谱角只有 2.19°，比 CAVE 测试集还低。注意这**不能**简单理解为"泛化能力强"——KAIST 的场景更平滑、噪声更低，且其反射率标定方式与 CAVE 不同，两者难度不可直接比较。它更多说明模型学到了**光谱的通用先验**（自然物体的反射率曲线有强相关性），而不是记住了 CAVE 的特定分布。

<p align="center">
  <img src="docs/kaist_generalization.png" width="860" alt="KAIST 跨域泛化结果">
</p>

### 精度与鲁棒性的权衡（重要）

本仓库还保留了一次**纯 CAVE 训练**的结果作对照：

| 训练配置 | CAVE 测试 MRAE | SAM | PSNR |
|---|---|---|---|
| 纯 CAVE，无退化增强 | **13.23%** | **9.07°** | **31.14 dB** |
| CAVE+KAIST，含退化增强 | 17.31% | 12.22° | 24.53 dB |

**加入 KAIST 和退化增强后，CAVE 上的理想指标反而变差了。** 这不是 bug，是明确的取舍：模型把容量分给了更通用的解，代价是在"理想输入"这个特定条件下不如专门优化的模型。

- 如果你只关心 CAVE 上的漂亮数字 → 去掉 KAIST 和增强重训
- 如果你要用在真实拍摄的照片上 → 当前配置更合理

本仓库的默认配置选择后者。

---

## 交互式控制台

<p align="center">
  <img src="docs/console.png" width="820" alt="Web 控制台界面">
</p>

```bash
python app.py
```

功能：

- 上传任意 RGB 图片
- 重建 31 波段高光谱
- 显示「光谱合成 RGB」（应接近输入，用于自检）与「假彩色图」
- **高光谱浏览器**：滑动查看任一波段灰度图
- **点击任意像素**查看该点的光谱曲线
- 下载 16-bit `.npy` 或 31 波段 TIFF

推理核心在 `inference.py`，大图采用 **256 px 分块 + Hann 窗权重拼接**，避免接缝。

---

## 项目结构

```
spec-re-example/
├── prepare_data.py      # 下载 CAVE + CIE 合成 RGB + 划分
├── add_kaist.py         # 下载 KAIST + 波段重采样对齐
├── train.py             # 模型定义 + 训练循环 + 退化增强 + 早停
├── eval.py              # MRAE / RMSE / SAM / PSNR 评估
├── inference.py         # 推理核心（分块 + 拼接）
├── visualize.py         # 对比图 + 误差热图
├── app.py               # Gradio 交互控制台
├── build_report.py      # 生成 PDF/DOCX 报告
├── checkpoints/
│   └── best.pt          # 训练好的权重（655 KB）
├── docs/                # README 用图
├── requirements.txt
└── README.md
```

---

## 复现细节

**环境实测**：Python 3.12、PyTorch 2.15.0+cpu、NumPy 2.3.5

**硬件**：AMD Ryzen 7 8845HS（8 核 16 线程），32 GB 板载 LPDDR5-6400，**无 NVIDIA GPU**（Radeon 780M 核显）

**训练实测**：

| 配置 | 每 epoch | patches/epoch |
|---|---|---|
| 24 场景 × pps16 | ~26 s | 384 |
| 51 场景 × pps16 | ~60 s | 816 |

完整训练 **epoch 137 早停**（最佳 val=0.0351 @ epoch 97），总耗时约 2.3 小时。

**关于 GPU**：本机核显无法用于训练——无 CUDA；`torch-directml` 在可用源中无匹配版本。代码会自动检测 CUDA 并启用 bf16 AMP，有 N 卡的机器上可直接用：

```bash
python train.py --epochs 300 --batch 16 --patch 128 --pps 16 --max-hours 24
```

---

## 局限与诚实说明

这一节比上面的指标更重要。

1. **MRAE 的分母不是 NTIRE 官方定义。** 本项目用 `gt + 0.01` 防止 `gt ≈ 0` 处爆炸，与官方评测脚本的数值**不可直接对比**。要跟论文对齐需换成官方实现。

2. **任务被简化了。** 输入 RGB 是用 CIE 函数从光谱**正向合成**的理想 RGB，不含真实相机的拜耳阵列、镜头色差、自动白平衡、厂商色调曲线。即使加了退化增强，仍比 NTIRE "Real World" 赛道简单得多。

3. **数据规模小。** 24 个训练场景 vs SOTA 用的 ARAD_1K（1000 张）。泛化上限受此限制。

4. **模型很小（16 万参数）。** 对比 MST++ 等光谱 Transformer（数百万参数）差距明显。本项目的价值在"端到端可复现"，不在刷指标。

5. **不要用于定量测量。** 输出应视为「光谱形状合理的估计」。用于农业/医学/工业检测等定量场景会产生错误结论。

6. **CAVE 上的指标退步是主动选择。** 见[精度与鲁棒性的权衡](#精度与鲁棒性的权衡重要)。

---

## 引用与致谢

本项目的模型与代码为原创实现，数据来自以下工作，使用时请一并引用：

```bibtex
@article{arad2022ntire,
  title={NTIRE 2022 Spectral Recovery Challenge and Data Set},
  author={Arad, Boaz and Timofte, Radu and others},
  journal={CVPR Workshops},
  year={2022}
}

@article{choi2017high,
  title={High-Quality Hyperspectral Reconstruction Using a Spectral Prior},
  author={Choi, Inchang and Jeon, Daniel S. and Nam, Giljoo and Gutierrez, Diego and Kim, Min H.},
  journal={ACM Transactions on Graphics (SIGGRAPH Asia)},
  year={2017},
  volume={36},
  number={6}
}
```

- CAVE 多光谱数据集：Columbia University CAVE Lab
- KAIST 高光谱数据集：KAIST VCLAB
- 数据集镜像：[danaroth/cave](https://hf-mirror.com/datasets/danaroth/cave)、[danaroth/kaist-hyperspectral](https://hf-mirror.com/datasets/danaroth/kaist-hyperspectral)

---

## 许可

代码采用 [MIT License](LICENSE)。

**数据集不包含在本仓库中**，各自遵循原始许可，请从上述来源自行下载并遵守其条款。
