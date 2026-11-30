# -*- coding: utf-8 -*-
"""生成《RGB→高光谱重建：数据集与 RTX 5060 训练方案》报告 docx。"""
import docx
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

DOC_PATH = r"C:\Users\huang\Desktop\图片转高光谱\RGB转高光谱_数据集与训练方案报告.docx"

doc = Document()

# 页面与默认字体
for section in doc.sections:
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)

style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.line_spacing = 1.25

for name, size, color in [("Heading 1", 16, "1F4E79"), ("Heading 2", 13, "2E74B5"), ("Heading 3", 11.5, "2E74B5")]:
    st = doc.styles[name]
    st.font.name = "Calibri"
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = RGBColor.from_string(color)
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    rf.set(qn("w:eastAsia"), "微软雅黑")
    st.paragraph_format.space_before = Pt(14)
    st.paragraph_format.space_after = Pt(6)


def add_hyperlink(paragraph, url, text):
    part = paragraph.part
    r_id = part.relate_to(url, docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    c = OxmlElement("w:color"); c.set(qn("w:val"), "0563C1"); rPr.append(c)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rPr.append(u)
    rf = OxmlElement("w:rFonts"); rf.set(qn("w:eastAsia"), "微软雅黑"); rPr.append(rf)
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "20"); rPr.append(sz)
    new_run.append(rPr)
    t = OxmlElement("w:t"); t.text = text; new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)
    return hyperlink


def p(text="", bold=False, size=None):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    return para


def bullet(text, bold_prefix=None):
    para = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        r = para.add_run(bold_prefix); r.bold = True
    para.add_run(text)
    return para


def numbered(text, bold_prefix=None):
    para = doc.add_paragraph(style="List Number")
    if bold_prefix:
        r = para.add_run(bold_prefix); r.bold = True
    para.add_run(text)
    return para


def link_line(label, url, note=None):
    para = doc.add_paragraph()
    para.paragraph_format.left_indent = Cm(0.6)
    r = para.add_run(label + "：")
    r.font.size = Pt(9.5)
    add_hyperlink(para, url, url)
    if note:
        r2 = para.add_run("（" + note + "）")
        r2.font.size = Pt(9)
        r2.font.color.rgb = RGBColor.from_string("808080")
    return para


# ============ 封面标题 ============
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
tr = title.add_run("RGB → 高光谱重建\n数据集调研与 RTX 5060 训练方案")
tr.bold = True
tr.font.size = Pt(22)
tr.font.color.rgb = RGBColor.from_string("1F4E79")

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sr = sub.add_run("2026 年 11 月 23 日 · 基于本次会话在线核验的公开资料")
sr.font.size = Pt(10)
sr.font.color.rgb = RGBColor.from_string("808080")

# ============ 摘要 ============
doc.add_heading("摘要", level=1)
p("本报告回答两个问题：（1）是否存在“单张 RGB 图像 → 高光谱信息”的方法与可用数据集；（2）在一张 RTX 5060（8 GB 显存）上如何训练这类模型，并给出可动用更大算力的进阶路线。")
p("结论：该方向真实存在，学术术语为 spectral reconstruction / spectral recovery（光谱重建），CVPR NTIRE 挑战赛隔年举办一届。首选训练数据为 ARAD_1K（NTIRE 2022，1000 张自然场景高光谱图）。由于 3 通道恢复 30+ 波段是病态问题（同色异谱），纯端到端硬学有上限；物理先验（相机响应一致性）与预训练扩散先验是当前主要突破口。8 GB 单卡的推荐路线：MST++ 轻量 Transformer 基线 → 物理一致性损失 → Mamba/蒸馏 → 潜空间扩散或 Marigold 式 LoRA 微调。")

# ============ 0 前提澄清 ============
doc.add_heading("0. 前提澄清：YOLO27 与“图像转深度”", level=1)
p("YOLO27 确实存在，但它是端到端目标检测器，不是“图像转深度”模型。Ultralytics 官方的 YOLO 演进综述（YOLOv5 → v8 → 11 → 26 → 27）将其定位为 NMS-free 检测器；截至 2026 年 9 月的第三方评测论文注明 YOLO27 已发布但公开可训练权重尚未完全放出。")
link_line("YOLO 演进综述", "https://arxiv.org/abs/2510.09653")
link_line("YOLO 跨代评测（果园场景）", "https://arxiv.org/abs/2608.23636")
p("“单张图预测稠密物理量”的正确类比是 Marigold（CVPR 2024）：以预训练扩散模型为先验，单卡微调数天即可完成单目深度估计。这一范式可直接平移到 RGB→高光谱，是本报告进阶路线 C-4 的依据。")
link_line("Marigold", "https://arxiv.org/abs/2312.02145")

# ============ 1 问题定义 ============
doc.add_heading("1. 问题定义与难点", level=1)
p("任务：输入单张 RGB 图像（3 通道），输出高光谱数据立方体（通常 31 个波段，400–700 nm，10 nm 间隔；NTIRE 标准设定）。")
bullet("病态性：3 → 31+ 通道欠定，存在同色异谱（metamerism）——不同光谱可产生相同 RGB。仅靠像素级回归无法唯一恢复光谱。", bold_prefix="")
bullet("相机依赖：RGB 由相机光谱响应函数（SRF）积分而来；换相机即换退化算子，跨相机泛化是核心考题。")
bullet("数据稀缺：真实配对 RGB–HSI 数据远少于深度/分割等领域，最大自然场景数据集仅千张量级。")
bullet("评测指标：MRAE（平均相对绝对误差）、RMSE、SAM（光谱角）。数字好看不等于物理恢复正确，应以跨数据集泛化为最终检验。")

# ============ 2 数据集 ============
doc.add_heading("2. 数据集（本次在线核验）", level=1)

doc.add_heading("2.1 ARAD_1K（NTIRE 2022）——首选训练集", level=2)
p("1000 张自然场景高光谱图像，迄今最大的自然场景 HS 数据集。挑战赛任务设定：用已标定相机从 HSI 合成 RGB，并加入 JPEG 压缩与传感器采集噪声，贴近真实拍摄条件。241 支队伍报名、60 支进入决赛。最新工作（如 OmniHSR）均以 ARAD 为标准训练集。")
link_line("CVF 官方论文页（已验证可访问）", "https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/html/Arad_NTIRE_2022_Spectral_Recovery_Challenge_and_Data_Set_CVPRW_2022_paper.html")
link_line("arXiv", "https://arxiv.org/abs/2205.03621")
p("官方仓库地址为 github.com/boazarad/ARAD_1K（仓库地址，未能在线验证：本机网络无法访问 GitHub；获取方式以 NTIRE 2022 论文内说明为准）。", size=9.5)

doc.add_heading("2.2 NTIRE 2020 数据集——补充训练/对照", level=2)
p("510 张高光谱图像，分 Clean 与 Real World 两个赛道；Real World 赛道含真实相机噪声与压缩伪影。")
link_line("arXiv", "https://arxiv.org/abs/2005.03412")

doc.add_heading("2.3 经典小数据集——留作泛化考卷", level=2)
p("CAVE（32 场景）、Harvard（50+ 场景）、ICVL（200+ 场景）、KAIST 等经典数据集常用于跨数据集泛化测试。本次核验中官网均不可达：CAVE 返回 HTTP 500，Harvard 与 KAIST 页面 404，ICVL 连接失败——没查到链接。建议通过引用它们的论文（如 OmniHSR）附带的仓库/镜像获取。")

doc.add_heading("2.4 数据不足时的合成路线", level=2)
p("用 Mitsuba 3 光谱渲染器从物理材质渲染 RGB–光谱配对数据，已有论文验证可行（水下连续光谱恢复）。适合扩充特定域（材质、光照）的训练对。")
link_line("基于 Mitsuba 3 的光谱合成", "https://arxiv.org/abs/2509.13577")

# ============ 3 训练方案 ============
doc.add_heading("3. RTX 5060（8 GB）训练方案", level=1)

doc.add_heading("3.0 环境前提", level=2)
bullet("RTX 5060 为 Blackwell 架构（sm_120），必须使用 CUDA 12.8+ 构建的 PyTorch（2.7 及以上），否则无法运行。")
bullet("全程开启 bf16 AMP（Blackwell tensor core 原生支持）；显存紧张时叠加梯度检查点与梯度累积。")
bullet("注意：当前会话所在的 HONOR 笔记本（Ryzen 7 8845HS + Radeon 780M）无 CUDA，训练须在装有 5060 的机器上进行。")

doc.add_heading("3.1 方案 A：MST++ 轻量 Transformer 基线（先跑通）", level=2)
p("MST++（Multi-stage Spectral-wise Transformer）是 NTIRE 2022 光谱重建冠军，专为高效设计，参数量小，8 GB 显存绰绰有余（预计占用 2–4 GB）。")
link_line("arXiv", "https://arxiv.org/abs/2204.07908")
p("仓库 github.com/caiyuanhao1998/MST-plus-plus 与 HuggingFace 在线 demo（均为论文摘要中给出，未能在线验证）。", size=9.5)
bullet("数据：ARAD_1K，随机裁剪 256×256 patch，batch 8–16；显存有余可升到 384 patch。")
bullet("优化：AdamW + cosine 学习率退火，bf16 AMP。")
bullet("损失：L1 + SAM（光谱角）；评测：MRAE / RMSE / SAM（挑战赛标准）。")
bullet("增强：随机翻转旋转 + JPEG 压缩模拟 + 传感器噪声——这是 ARAD_1K 任务设定的一部分，省略会高估性能。")

doc.add_heading("3.2 方案 B：物理约束（零额外显存，性价比最高）", level=2)
p("在方案 A 上增加相机响应前向一致性损失：把预测的高光谱立方体经已知相机光谱响应函数重新积分渲染回 RGB，要求与输入一致（可微逆渲染）。再叠加光谱平滑/低秩先验。可显著缓解病态性、改善跨相机泛化，几乎不占额外显存。")
link_line("可微逆渲染 RGB→HSI", "https://arxiv.org/abs/2509.06749")

doc.add_heading("3.3 方案 C：更大算力的进阶路线（按 8 GB 可行性排序）", level=2)

doc.add_heading("C-1 Mamba 架构：M3SR", level=3)
p("多尺度多感知 Mamba。状态空间模型对光谱维是线性复杂度，比注意力省显存，适合 31+ 波段长序列建模，8 GB 可训。")
link_line("arXiv", "https://arxiv.org/abs/2601.08293")

doc.add_heading("C-2 知识蒸馏：HYDRA", level=3)
p("混合知识蒸馏：先训大教师（显存不够就用梯度累积凑等效 batch），再蒸馏出小学生模型。推理端极省，适合部署。")
link_line("arXiv", "https://arxiv.org/abs/2510.16664")

doc.add_heading("C-3 潜空间扩散：ULDM", level=3)
p("RGB 预训练 + 光谱自编码器（SpeUAE/SpaAE）+ 潜空间扩散，取得光谱重建 SOTA 并支持重光照。8 GB 训法：两阶段拆开——先训小光谱 AE，再在 64×64 潜空间 patch 上训小 UNet；bf16 + 梯度检查点 + batch 1–4 + 梯度累积。不要端到端全分辨率训扩散。")
link_line("arXiv", "https://arxiv.org/abs/2507.12967")

doc.add_heading("C-4 Marigold 式预训练先验微调（单卡最划算的“大算力”路线）", level=3)
p("不从零训练，而是拿预训练图像扩散先验，用 RGB–HSI 配对数据微调做光谱预测。Marigold 证明单卡数天可完成同类任务；8 GB 上建议 LoRA 微调 + 低分辨率潜空间 + 梯度累积，避开全参数微调的显存墙。")
link_line("Marigold", "https://arxiv.org/abs/2312.02145")

doc.add_heading("3.4 参照系：小模型也能强泛化", level=2)
p("OmniHSR：仅 0.538M 参数、只用 ARAD 训练，即可泛化到 6 个未见数据集（含 Pavia U、Chikusei）、×2–×48 光谱超分。这说明该领域不是拼参数量，而是拼数据质量与先验设计——对 8 GB 单卡是好消息。")
link_line("arXiv", "https://arxiv.org/abs/2609.39926")

# ============ 4 路线图 ============
doc.add_heading("4. 推荐路线图", level=1)
tbl = doc.add_table(rows=5, cols=4)
tbl.style = "Light Grid Accent 1"
tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
headers = ["阶段", "内容", "预期产出", "显存预估"]
rows = [
    ["第 1 步", "复现 MST++ 基线（ARAD_1K，方案 A）", "MRAE / RMSE / SAM 基准数", "2–4 GB"],
    ["第 2 步", "加物理一致性损失 + SAM（方案 B）", "低成本涨点，验证物理先验收益", "≈ 基线"],
    ["第 3 步", "换 Mamba 骨干或蒸馏（C-1 / C-2）", "效率–精度权衡实验", "4–7 GB"],
    ["第 4 步", "潜空间扩散 / LoRA 微调先验（C-3 / C-4）", "冲 SOTA 的研究赌注", "7–8 GB（需累积）"],
]
for j, h in enumerate(headers):
    cell = tbl.rows[0].cells[j]
    cell.text = h
    for r in cell.paragraphs[0].runs:
        r.bold = True
for i, row in enumerate(rows, start=1):
    for j, v in enumerate(row):
        tbl.rows[i].cells[j].text = v
for row in tbl.rows:
    for cell in row.cells:
        for para in cell.paragraphs:
            for r in para.runs:
                r.font.size = Pt(9.5)
                r.element.get_or_add_rPr()
                rf = OxmlElement("w:rFonts"); rf.set(qn("w:eastAsia"), "微软雅黑")
                r.element.rPr.append(rf)

p("")
p("预期管理：3→31 波段本质病态，评测数字好看不等于物理上恢复正确；跨相机、跨数据集泛化（OmniHSR 式考卷）才是这套方法真正的价值所在。", bold=True)

# ============ 5 参考文献 ============
doc.add_heading("5. 参考文献（全部为本次会话核验过的链接）", level=1)
refs = [
    ("[1] YOLO 演进综述（YOLOv5→27）", "https://arxiv.org/abs/2510.09653"),
    ("[2] YOLO 跨代评测（果园场景，注明 YOLO27 权重状态）", "https://arxiv.org/abs/2608.23636"),
    ("[3] Marigold：扩散先验单目深度估计（CVPR 2024）", "https://arxiv.org/abs/2312.02145"),
    ("[4] NTIRE 2022 Spectral Recovery Challenge and Data Set（ARAD_1K）", "https://arxiv.org/abs/2205.03621"),
    ("[5] NTIRE 2022 官方 CVF 论文页", "https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/html/Arad_NTIRE_2022_Spectral_Recovery_Challenge_and_Data_Set_CVPRW_2022_paper.html"),
    ("[6] NTIRE 2020 Spectral Reconstruction Challenge（510 张）", "https://arxiv.org/abs/2005.03412"),
    ("[7] MST++：NTIRE 2022 冠军，高效光谱重建 Transformer", "https://arxiv.org/abs/2204.07908"),
    ("[8] 可微逆渲染 RGB→高光谱", "https://arxiv.org/abs/2509.06749"),
    ("[9] Mitsuba 3 光谱渲染合成训练数据（水下光谱恢复）", "https://arxiv.org/abs/2509.13577"),
    ("[10] M3SR：多尺度多感知 Mamba 光谱重建", "https://arxiv.org/abs/2601.08293"),
    ("[11] HYDRA：混合知识蒸馏光谱重建", "https://arxiv.org/abs/2510.16664"),
    ("[12] ULDM：潜空间扩散光谱重建与重光照", "https://arxiv.org/abs/2507.12967"),
    ("[13] OmniHSR：0.538M 参数、仅 ARAD 训练的强泛化光谱超分", "https://arxiv.org/abs/2609.39926"),
]
for label, url in refs:
    para = doc.add_paragraph()
    para.paragraph_format.space_after = Pt(3)
    r = para.add_run(label + "  ")
    r.font.size = Pt(9.5)
    add_hyperlink(para, url, url)

p("")
note = p("链接核验说明：以上 arXiv 与 CVF 链接均在本次会话中实际访问核验。GitHub 仓库（ARAD_1K、MST-plus-plus）因本机网络限制未能在线验证，已在正文标注；CAVE / Harvard / ICVL / KAIST 官网本次不可达，标注为“没查到链接”。", size=9)
for r in note.runs:
    r.font.color.rgb = RGBColor.from_string("808080")

doc.save(DOC_PATH)
print("saved:", DOC_PATH)
