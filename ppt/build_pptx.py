# -*- coding: utf-8 -*-
"""生成组会汇报 PPT:KV Cache 动态多副本研究。数据来自 CODE/README.md 与 results/(v3 口径)。"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
FONT = "微软雅黑"
PRIMARY = RGBColor(0x1F, 0x4E, 0x79)   # 深蓝
ACCENT = RGBColor(0x2E, 0x86, 0xC1)    # 亮蓝
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x1E, 0x84, 0x49)
ORANGE = RGBColor(0xD6, 0x89, 0x10)
GRAY = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x22, 0x22, 0x22)
LIGHT = RGBColor(0xF2, 0xF6, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SW, SH = Inches(13.333), Inches(7.5)
prs = Presentation()
prs.slide_width, prs.slide_height = SW, SH
BLANK = prs.slide_layouts[6]

def _set_run(r, text, size=18, bold=False, color=DARK, italic=False):
    r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
    r.font.color.rgb = color; r.font.name = FONT
    rPr = r._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        e = rPr.find(qn(tag))
        if e is None:
            e = rPr.makeelement(qn(tag), {}); rPr.append(e)
        e.set("typeface", FONT)

def add_text(slide, x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.0, space_after=0, wrap=True):
    """runs: list of paragraphs; each paragraph = list of (text, kw) run tuples."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = wrap; tf.vertical_anchor = anchor
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = line_spacing
        if space_after: p.space_after = Pt(space_after)
        for text, kw in para:
            _set_run(p.add_run(), text, **kw)
    return tb

def add_bullets(slide, x, y, w, h, items, size=17, gap=8, line_spacing=1.06):
    """items: (text_or_segments, level, opts) ; opts: bold/color/size/prefix"""
    paras = []
    for it in items:
        if len(it) == 2: content, level = it; opts = {}
        else: content, level, opts = it
        prefix = opts.get("prefix", "• " if level == 0 else "– ")
        indent = "      " * level
        sz = opts.get("size", size if level == 0 else size - 1.5)
        segs = [(indent + prefix, {"size": sz, "bold": False, "color": opts.get("color", DARK)})]
        if isinstance(content, str): content = [(content, {})]
        for text, kw in content:
            d = {"size": sz, "bold": False, "color": opts.get("color", DARK)}; d.update(kw)
            segs.append((text, d))
        paras.append(segs)
    return add_text(slide, x, y, w, h, paras, line_spacing=line_spacing, space_after=gap)

def add_title_bar(slide, title, tag=""):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(0.92))
    bar.fill.solid(); bar.fill.fore_color.rgb = PRIMARY; bar.line.fill.background()
    bar.shadow.inherit = False
    acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(0.92), SW, Inches(0.045))
    acc.fill.solid(); acc.fill.fore_color.rgb = ORANGE; acc.line.fill.background()
    acc.shadow.inherit = False
    add_text(slide, Inches(0.45), Inches(0.10), Inches(11.2), Inches(0.75),
             [[(title, {"size": 25, "bold": True, "color": WHITE})]], anchor=MSO_ANCHOR.MIDDLE)
    if tag:
        add_text(slide, Inches(10.6), Inches(0.10), Inches(2.45), Inches(0.75),
                 [[(tag, {"size": 13, "bold": True, "color": RGBColor(0xF5, 0xB7, 0xB1) if tag else WHITE})]],
                 align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)

def add_image_fit(slide, path, x, y, max_w, max_h, align="center"):
    im = Image.open(path); iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    px = x + (max_w - w) // 2 if align == "center" else x
    py = y + (max_h - h) // 2
    slide.shapes.add_picture(path, px, py, w, h)

def add_table(slide, x, y, w, h, header, rows, col_widths=None, font_size=14, row_h=0.42):
    gt = slide.shapes.add_table(len(rows) + 1, len(header), x, y, w, h)
    table = gt.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Emu(int(w * cw / total))
    for j, htext in enumerate(header):
        c = table.cell(0, j)
        c.fill.solid(); c.fill.fore_color.rgb = PRIMARY
        c.margin_top = c.margin_bottom = Pt(2)
        p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        _set_run(p.add_run(), htext, size=font_size, bold=True, color=WHITE)
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            text, opts = cell if isinstance(cell, tuple) else (cell, {})
            c = table.cell(i + 1, j)
            c.fill.solid()
            c.fill.fore_color.rgb = LIGHT if i % 2 == 0 else WHITE
            c.margin_top = c.margin_bottom = Pt(2)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            d = {"size": font_size, "bold": False, "color": DARK}; d.update(opts)
            _set_run(p.add_run(), text, **d)
    return table

def new_slide(title=None, tag=""):
    s = prs.slides.add_slide(BLANK)
    if title: add_title_bar(s, title, tag)
    return s

# ============ S1 标题页 ============
s = new_slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
bg.fill.solid(); bg.fill.fore_color.rgb = PRIMARY; bg.line.fill.background(); bg.shadow.inherit = False
band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(4.62), SW, Inches(0.06))
band.fill.solid(); band.fill.fore_color.rgb = ORANGE; band.line.fill.background(); band.shadow.inherit = False
add_text(s, Inches(0.9), Inches(1.55), Inches(11.5), Inches(1.9),
         [[("KV Cache 动态多副本:用预测换存储", {"size": 44, "bold": True, "color": WHITE})],
          [("—— 从「为什么固定 3 副本」到「按预测分档副本数」", {"size": 22, "color": RGBColor(0xBD, 0xD5, 0xEA)})]],
         line_spacing=1.25)
add_text(s, Inches(0.9), Inches(4.95), Inches(11.5), Inches(1.6),
         [[("组会汇报 · 2026 年 11 月", {"size": 18, "color": WHITE})],
          [("实验系统:vLLM 0.33 + LMCache 0.5.8(8×H20) | 数据:WildChat-1M / DeepSeek-V4.1 tokenizer", {"size": 14, "color": RGBColor(0xBD, 0xD5, 0xE8)})],
          [("全部结果可复现:CODE/README.md | 图表:CODE/ppt/", {"size": 14, "color": RGBColor(0xBD, 0xD5, 0xE8)})]],
         line_spacing=1.3)

# ============ S2 背景与问题 ============
s = new_slide("背景:KV Cache 复用与「固定 3 副本」惯例", "背景")
add_bullets(s, Inches(0.55), Inches(1.25), Inches(12.3), Inches(5.9), [
    ([("多轮对话中,历史 KV Cache 可复用:避免重复 prefill,显著降低 TTFT(首 token 延迟)", {})], 0, {"size": 18}),
    ([("vLLM + LMCache 架构:KV 以 256-token chunk 写入 L2 存储桶;存储桶会故障,需要多副本容错", {})], 0, {"size": 18}),
    ([("业界惯例(源自 HDFS):", {}), ("固定 3 副本", {"bold": True, "color": PRIMARY}),
      ("。但 KV Cache 是可再生的缓存数据——丢了可以重算,与不可再生的文件数据本质不同", {})], 0, {"size": 18}),
    ("", 0, {"size": 8, "prefix": ""}),
    ([("本研究的两个核心问题", {"bold": True, "color": PRIMARY, "size": 20})], 0, {"prefix": ""}),
    ([("① 固定 3 副本是最优吗?换成 1/2/4/…/10 副本,可用性、TTFT、存储怎么变?", {})], 1, {"size": 18, "prefix": ""}),
    ([("② 能否按「这轮对话还会不会有下一轮」动态决定副本数,在保住可用性的同时省下存储?", {})], 1, {"size": 18, "prefix": ""}),
], gap=12)

# ============ S3 实验系统与口径 ============
s = new_slide("实验系统与统计口径", "实验设置")
add_bullets(s, Inches(0.45), Inches(1.25), Inches(6.9), Inches(5.9), [
    ([("数据:", {"bold": True}), ("WildChat-1M 真实对话 837,989 会话 / 196 万轮,DeepSeek-V4.1 tokenizer 逐轮重算", {})], 0),
    ([("存储:", {"bold": True}), ("200 桶 × 20GB = 4TB;贪心 top-k 放置;读时修复", {})], 0),
    ([("故障:", {"bold": True}), ("每逻辑小时随机清空 2 桶(q=1%);策略 3 种子、扫描 10 种子", {})], 0),
    ([("TTFT:", {"bold": True}), ("8×H20 真实 vLLM+LMCache 校准解析模型(R²=0.74)", {})], 0),
    ([("指标:", {"bold": True}), ("前缀命中率 / 可用性(≥99.9% 为优秀)/ TTFT / 存储节省 / 修复块数", {})], 0),
    ([("评估:", {"bold": True}), ("test split 58.8 万轮,六策略全部跑完 trace", {})], 0),
], size=15.5, gap=10)
add_image_fit(s, f"{ASSETS}/setup_diagram.png", Inches(7.35), Inches(1.35), Inches(5.5), Inches(5.5))

# ============ S4 可用性曲线 ============
s = new_slide("研究一:可用性随固定副本数 k 的变化", "研究一")
add_image_fit(s, f"{ASSETS}/avail_line_vs_k.png", Inches(0.45), Inches(1.2), Inches(9.6), Inches(5.3))
add_bullets(s, Inches(10.15), Inches(1.5), Inches(2.9), Inches(4.8), [
    ([("可用性单调上升:", {"bold": True}), ("99.592%(k=1) → 99.945%(k=3) → 99.987%(k=10)", {})], 0, {"size": 15}),
    ([("相对提升逐级骤减:", {"bold": True}), ("1→2 消除剩余损失 74%;2→3 仅 48%;3→4 仅 32%", {})], 0, {"size": 15}),
    ([("k=3 跨过 99.9% 优秀线;4→5 起边际收益 <0.01pp,低于种子噪声(膝点 k=5)", {})], 0, {"size": 15}),
    ([("仿真实测(10 种子)与理论模型全程吻合,偏差 ≤3.7%", {})], 0, {"size": 15}),
], gap=14)

# ============ S5 关键发现 ============
s = new_slide("关键发现:3 副本往上——收益没了,成本还在", "研究一")
add_image_fit(s, f"{ASSETS}/ttft_storage_vs_k.png", Inches(0.55), Inches(1.12), Inches(12.2), Inches(4.35))
add_bullets(s, Inches(0.55), Inches(5.62), Inches(12.3), Inches(1.7), [
    ([("可用性边际收益:1→2 ", {}), ("+0.30pp", {"bold": True, "color": GREEN}), (",2→3 ", {}),
      ("+0.05pp", {"bold": True, "color": ORANGE}), (",3→4 ", {}), ("+0.02pp", {"bold": True, "color": RED}),
      (",k≥5 后 <0.01pp(低于 10 种子统计噪声)", {})], 0, {"size": 15.5}),
    ([("TTFT:k=3 的 96.2ms → k=10 的 96.0ms 几乎不动;存储写入却随 k 线性增长(k=10 是 3.3 倍)", {})], 0, {"size": 15.5}),
    ([("结论:固定 3 副本恰好坐在收益膝点上;继续加副本,只买到存储账单", {"bold": True, "color": PRIMARY})], 0, {"size": 16}),
], gap=7)

# ============ S6 理论解释 ============
s = new_slide("理论解释:为什么 2→3 之后收益骤降?", "研究一")
add_bullets(s, Inches(0.55), Inches(1.3), Inches(12.3), Inches(5.8), [
    ([("修复感知马尔可夫模型:逐 chunk 追踪「写入/重建 → 读取」的存活过程,无需拟合即可全程预测 A(k),偏差 ≤3.7%", {})], 0, {"size": 17}),
    ("", 0, {"size": 6, "prefix": ""}),
    ([("机制一 · 暴露长尾:", {"bold": True, "color": PRIMARY}),
      ("依赖暴露时长 p50=0h、p99=64h、max=818h;长尾区间单桶存活率已≈0,多副本收益被 [1−0.99^h]^k 的饱和效应压缩", {})], 0, {"size": 17}),
    ([("机制二 · 读时修复兜底:", {"bold": True, "color": PRIMARY}),
      ("丢失即重建,同一 chunk 不会重复计损(仅修复机制就贡献 +0.36pp @k=3)", {})], 0, {"size": 17}),
    ([("机制三 · 贪心放置相关性:", {"bold": True, "color": PRIMARY}),
      ("同轮 chunk 共享桶组「同生共死」,请求粒度命中 99.44% 显著高于随机放置 99.32%", {})], 0, {"size": 17}),
    ("", 0, {"size": 6, "prefix": ""}),
    ([("→ 「3 副本」是暴露分布 + 修复机制共同决定的结构膝点,不是魔法数字", {"bold": True, "color": GREEN, "size": 18})], 0, {"prefix": ""}),
], gap=10)

# ============ S7 转折 ============
s = new_slide("转折:所有轮次都值得 3 副本吗?", "研究二")
add_image_fit(s, f"{ASSETS}/session_stats.png", Inches(0.55), Inches(1.12), Inches(12.2), Inches(4.35))
add_bullets(s, Inches(0.55), Inches(5.62), Inches(12.3), Inches(1.7), [
    ([("60.4% 的会话只有一轮(506,506 / 837,989)", {"bold": True, "color": RED}),
      (":KV 写完后再无复用,为其存 3 副本≈纯浪费", {})], 0, {"size": 15.5}),
    ([("轮次间隔中位数仅 2.1 分钟,95.5% 的下一轮在 1 小时内到来", {"bold": True, "color": GREEN}),
      ("→「本轮之后是否还有下一轮」是可以预测的", {})], 0, {"size": 15.5}),
    ([("思路:预测有下一轮的概率高 → 多副本;概率低 → 少副本。按预测分档,而非一刀切", {"bold": True, "color": PRIMARY})], 0, {"size": 16}),
], gap=7)

# ============ S8 动态多副本方案 ============
s = new_slide("动态多副本方案:预测概率 → 分档副本数", "研究二")
add_image_fit(s, f"{ASSETS}/flow_dynamic.png", Inches(0.7), Inches(1.25), Inches(11.9), Inches(3.9))
add_bullets(s, Inches(0.55), Inches(5.35), Inches(12.3), Inches(1.9), [
    ([("每轮请求完成后,预测器输出 p = P(1 小时内有下一轮),双阈值分档:", {}),
      ("p≥a → 3 副本;b≤p<a → 2 副本;p<b → 1 副本", {"bold": True, "color": PRIMARY})], 0, {"size": 16}),
    ([("预测器:LightGBM / MLP / LPC / WA;基线:固定 2 副本、固定 3 副本;阈值 (a,b) 只在 validation 上选取,test 一次性评估", {})], 0, {"size": 16}),
], gap=9)

# ============ S9 预测器质量 ============
s = new_slide("预测器质量(test 诊断)", "研究二")
add_table(s, Inches(0.7), Inches(1.35), Inches(11.9), Inches(2.6),
    ["预测器", "AUC", "acc@0.5", "阈值 (a, b)", "3 副本轮数", "2 副本轮数", "1 副本轮数"],
    [
        [("LightGBM", {"bold": True}), "0.699", "0.602", "(0.14, 0.13)", "92.1%", "0.2%", "7.6%"],
        [("MLP", {"bold": True}), "0.656", "0.602", "(0.06, 0.05)", "87.8%", "0.6%", "11.6%"],
        [("LPC", {"bold": True}), "0.703", "0.655", "(0.14, 0.13)", "90.5%", "0.1%", "9.5%"],
        [("WA", {"bold": True}), ("0.718", {"bold": True}), "0.693", "(0.42, 0.41)", ("100%", {"color": RED}), "0%", ("0%(退化)", {"color": RED})],
    ],
    col_widths=[2.0, 1.2, 1.3, 1.8, 1.7, 1.7, 1.9], font_size=14)
add_bullets(s, Inches(0.7), Inches(4.55), Inches(12.0), Inches(2.3), [
    ([("标签 = 未来 1 小时内有下一轮(正例率 54.9%);train/val/test = 5:2:3 整会话切分,无泄漏", {})], 0, {"size": 16}),
    ([("WA 预测质量最高(AUC 0.72)却退化为全 3 副本——问题不在预测层,而在阈值目标函数(4:1 偏向可用性)", {"color": RED})], 0, {"size": 16}),
], gap=10)

# ============ S10 主结果表 ============
s = new_slide("主结果:六策略对比(test 58.8 万轮 × 3 种子)", "研究二")
OK = {"color": GREEN, "bold": True}; BAD = {"color": RED, "bold": True}
add_table(s, Inches(0.6), Inches(1.4), Inches(12.1), Inches(3.4),
    ["策略", "前缀命中率", "可用性", "达标", "TTFT (ms)", "修复块数", "存储节省"],
    [
        [("固定 2 副本", {"bold": True}), "99.31%", ("99.89%", BAD), ("未达", BAD), "96.4", "5,089", ("33.3%", {"bold": True})],
        [("固定 3 副本", {"bold": True}), "99.44%", ("99.94%", OK), ("达标", OK), "96.2", "2,721", "—(基准)"],
        [("LightGBM", {"bold": True, "color": PRIMARY}), "99.43%", ("99.94%", OK), ("达标", OK), "96.2", "2,870", ("8.7%", {"bold": True, "color": PRIMARY})],
        [("MLP", {"bold": True}), "99.29%", ("99.85%", BAD), ("未达", BAD), "96.8", "7,059", ("20.7%", {"bold": True})],
        [("LPC", {"bold": True, "color": PRIMARY}), "99.43%", ("99.94%", OK), ("达标", OK), "96.2", "2,791", ("8.8%", {"bold": True, "color": PRIMARY})],
        [("WA", {"bold": True}), "99.44%", ("99.94%", OK), ("达标", OK), "96.2", "2,721", "0%"],
    ],
    col_widths=[2.1, 1.6, 1.5, 0.9, 1.5, 1.5, 1.7], font_size=15)
add_bullets(s, Inches(0.6), Inches(5.35), Inches(12.1), Inches(1.7), [
    ([("达标线 = 可用性 ≥99.9%;存储节省相对固定 3 副本;TTFT 为真实服务校准的解析模型", {})], 0, {"size": 14, "color": GRAY}),
    ([("LPC / LightGBM:可用性 99.94% 达标 + TTFT 与固定 3 副本差异 <0.1% + 存储省 8.8%/8.7%", {"bold": True, "color": PRIMARY})], 0, {"size": 16}),
], gap=8)

# ============ S11 结果分析 ============
s = new_slide("结果分析:达标且省钱 vs 省钱不达标", "研究二")
add_image_fit(s, f"{ASSETS}/strategy_tradeoff.png", Inches(0.55), Inches(1.15), Inches(9.5), Inches(4.5))
add_bullets(s, Inches(10.2), Inches(1.45), Inches(2.85), Inches(5.2), [
    ([("LPC / LightGBM:99.94% 达标 + 省 ~9% → ", {}), ("方案可行", {"bold": True, "color": GREEN})], 0, {"size": 14.5}),
    ([("MLP:省 20.7% 最激进,但 1 副本档(11.6% 轮次)在故障下形成单点 → 99.85% 不达标", {})], 0, {"size": 14.5}),
    ([("WA:阈值目标函数 4:1 偏向可用性 → 退化为固定 3 副本,节省 0%", {})], 0, {"size": 14.5}),
], gap=14)

# ============ S12 结论 ============
s = new_slide("结论", "总结")
add_bullets(s, Inches(0.55), Inches(1.4), Inches(12.3), Inches(5.4), [
    ([("研究一 · 固定副本:", {"bold": True, "color": PRIMARY}),
      ("3 副本位于可用性收益膝点——k>3 边际收益 <0.02pp 且被噪声淹没,存储却线性增长;理论模型(修复感知马尔可夫)全程预测偏差 ≤3.7%", {})], 0, {"size": 18}),
    ([("研究二 · 动态多副本:", {"bold": True, "color": PRIMARY}),
      ("预测「是否有下一轮」做副本分档可行——LPC / LightGBM 保持 99.94% 优秀可用性、TTFT 稳定(<0.1% 差异)、存储省 ~9%", {})], 0, {"size": 18}),
    ([("方法论:", {"bold": True, "color": PRIMARY}),
      ("真实服务(8×H20 vLLM+LMCache)校准的 TTFT 解析模型 + 理论模型,实验与理论互相印证", {})], 0, {"size": 18}),
    ("", 0, {"size": 10, "prefix": ""}),
    ([("一句话:固定 3 副本不亏,但「按预测分档」能在同样的可用性下,让存储开始省钱", {"bold": True, "color": GREEN, "size": 20})], 0, {"prefix": ""}),
], gap=14)

# ============ S13 后续方向 ============
s = new_slide("后续方向:把「省」推得更狠,把「档」分得更准", "展望")
add_bullets(s, Inches(0.55), Inches(1.4), Inches(12.3), Inches(5.5), [
    ([("阈值目标函数改造:", {"bold": True, "color": PRIMARY}),
      ("从「可用性优先打分」改为「≥99.9% 约束下最小化存储」——救活 WA,让阈值层不再退化", {})], 0, {"size": 17.5}),
    ([("分档条件优化:", {"bold": True, "color": PRIMARY}),
      ("连续 p→k 映射、代价敏感学习、结合暴露时长分档 → 目标:达到 MLP 级节省(~20%)且可用性达标", {})], 0, {"size": 17.5}),
    ([("细粒度分析:", {"bold": True, "color": PRIMARY}),
      ("分会话长度 / 轮次位置的可用性研究(进行中)", {})], 0, {"size": 17.5}),
    ([("端到端验证:", {"bold": True, "color": PRIMARY}),
      ("动态副本策略接入真实 vLLM + LMCache 服务全流程压测", {})], 0, {"size": 17.5}),
], gap=16)

# ============ S14 谢谢 ============
s = new_slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
bg.fill.solid(); bg.fill.fore_color.rgb = PRIMARY; bg.line.fill.background(); bg.shadow.inherit = False
band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(3.6), SW, Inches(0.05))
band.fill.solid(); band.fill.fore_color.rgb = ORANGE; band.line.fill.background(); band.shadow.inherit = False
add_text(s, Inches(0.9), Inches(2.45), Inches(11.5), Inches(1.0),
         [[("谢谢聆听,请批评指正!", {"size": 40, "bold": True, "color": WHITE})]], align=PP_ALIGN.CENTER)
add_text(s, Inches(0.9), Inches(4.0), Inches(11.5), Inches(1.2),
         [[("复现入口:CODE/README.md | 本 PPT 生成脚本:CODE/ppt/build_pptx.py", {"size": 15, "color": RGBColor(0xBD, 0xD5, 0xE8)})]],
         align=PP_ALIGN.CENTER)

# ============ 页脚 ============
for idx, slide in enumerate(prs.slides):
    if idx in (0, len(prs.slides.__iter__.__self__._sldIdLst) - 1):  # 首尾页不加
        continue
    add_text(slide, Inches(0.45), Inches(7.12), Inches(6.0), Inches(0.32),
             [[("KV Cache 动态多副本研究", {"size": 10, "color": GRAY})]])
    add_text(slide, Inches(12.3), Inches(7.12), Inches(0.75), Inches(0.32),
             [[(str(idx + 1), {"size": 10, "color": GRAY})]], align=PP_ALIGN.RIGHT)

out = os.path.join(HERE, "KVCache动态多副本研究汇报.pptx")
prs.save(out)
print("saved:", out, "slides:", len(prs.slides._sldIdLst))
