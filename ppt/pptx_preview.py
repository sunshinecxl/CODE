# -*- coding: utf-8 -*-
"""结构级 pptx 预览:按真实坐标/字号/颜色重绘每页,用于版式校验(非像素级渲染)。"""
import os, sys, unicodedata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from pptx import Presentation
from pptx.util import Emu
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

fm.fontManager.addfont(os.path.expanduser("~/.fonts/NotoSansSC-Regular.otf"))
plt.rcParams["font.family"] = "Noto Sans SC"
plt.rcParams["axes.unicode_minus"] = False
EMU_IN = 914400.0

def char_w(ch, size, bold):
    e = unicodedata.east_asian_width(ch)
    em = 1.0 if e in ("W", "F") else (0.55 if not bold else 0.60)
    return em * size / 72.0  # inches

def wrap_runs(runs, max_w):
    """runs: [(text,size,bold)] → lines: [[(text,size,bold),...],...] 按盒宽折行"""
    lines, cur, cur_w = [], [], 0.0
    for text, size, bold in runs:
        for ch in text:
            if ch == "\n":
                lines.append(cur); cur, cur_w = [], 0.0; continue
            w = char_w(ch, size, bold)
            if cur_w + w > max_w and cur:
                lines.append(cur); cur, cur_w = [], 0.0
            cur.append((ch, size, bold)); cur_w += w
    lines.append(cur)
    return lines

def draw_textframe(ax, tf, x, y, w, h):
    anchor = tf.vertical_anchor
    paras = []
    for p in tf.paragraphs:
        runs = []
        for r in p.runs:
            size = r.font.size.pt if r.font.size else 18
            bold = bool(r.font.bold)
            color = "#222222"
            try:
                if r.font.color and r.font.color.rgb: color = "#%02X%02X%02X" % tuple(r.font.color.rgb)
            except Exception: pass
            runs.append((r.text, size, bold, color))
        align = p.alignment
        ls = p.line_spacing if isinstance(p.line_spacing, float) else 1.0
        sa = p.space_after.pt / 72.0 if p.space_after else 0.0
        paras.append((runs, align, ls, sa))
    # 先算总高
    laid = []
    total_h = 0.0
    for runs, align, ls, sa in paras:
        if not runs:
            total_h += 0.12; laid.append(([], align, ls, sa, 0.10)); continue
        lines = wrap_runs([(t, s, b) for t, s, b, c in runs], w)
        maxs = max((s for _, s, _ in (r for line in lines for r in line)), default=14)
        lh = maxs * 1.28 * ls / 72.0
        total_h += lh * len(lines) + sa
        laid.append((lines, align, ls, sa, lh, runs))
    if anchor == MSO_ANCHOR.MIDDLE:
        cy = y + max(0.0, (h - total_h) / 2.0)
    else:
        cy = y + 0.03
    for entry in laid:
        if not entry[0]:
            cy += 0.12; continue
        lines, align, ls, sa, lh, runs = entry
        for line in lines:
            lw = sum(char_w(ch, s, b) for ch, s, b in line)
            if align == PP_ALIGN.CENTER: cx = x + max(0, (w - lw) / 2)
            elif align == PP_ALIGN.RIGHT: cx = x + max(0, w - lw)
            else: cx = x
            # 同行多 run:按最大 size 的基线
            base = max((s for _, s, _ in line), default=14)
            for ch, s, b in line:
                color = next((c for t2, s2, b2, c in runs if True), "#222222")
                # 找该字符所属 run 的颜色:逐 run 顺序匹配过于复杂,按段落首 run 颜色近似
                ax.text(cx, cy + lh * 0.72, ch, fontsize=s * 0.96, color=runs_color(runs, ch),
                        weight="bold" if b else "normal", family="Noto Sans SC")
                cx += char_w(ch, s, b)
            cy += lh
        cy += sa

_runs_color_map = {}
def runs_color(runs, ch):
    return "#222222" if not runs else runs[0][3]

def draw_textframe2(ax, tf, x, y, w, h):
    """改进版:逐 run 渲染,保留各自颜色。"""
    anchor = tf.vertical_anchor
    paras = []
    for p in tf.paragraphs:
        runs = []
        for r in p.runs:
            size = r.font.size.pt if r.font.size else 18
            bold = bool(r.font.bold)
            color = "#222222"
            try:
                if r.font.color and r.font.color.rgb: color = "#%02X%02X%02X" % tuple(r.font.color.rgb)
            except Exception: pass
            runs.append((r.text, size, bold, color))
        align = p.alignment
        ls = p.line_spacing if isinstance(p.line_spacing, float) else 1.0
        sa = p.space_after.pt / 72.0 if p.space_after else 0.0
        paras.append((runs, align, ls, sa))
    laid = []; total_h = 0.0
    for runs, align, ls, sa in paras:
        if not runs:
            laid.append((None, align, ls, sa, 0.14)); total_h += 0.14; continue
        lines, cur, cur_w = [], [], 0.0
        for text, s, b, c in runs:
            for ch in text:
                if ch == "\n": lines.append(cur); cur, cur_w = [], 0.0; continue
                cw = char_w(ch, s, b)
                if cur_w + cw > w and cur: lines.append(cur); cur, cur_w = [], 0.0
                cur.append((ch, s, b, c)); cur_w += cw
        lines.append(cur)
        maxs = max((s for line in lines for _, s, _, _ in line), default=14)
        lh = maxs * 1.30 * ls / 72.0
        total_h += lh * len(lines) + sa
        laid.append((lines, align, ls, sa, lh))
    cy = y + max(0.0, (h - total_h) / 2.0) if anchor == MSO_ANCHOR.MIDDLE else y + 0.04
    for lines, align, ls, sa, lh in laid:
        if lines is None: cy += 0.14; continue
        for line in lines:
            lw = sum(char_w(ch, s, b) for ch, s, b, _ in line)
            if align == PP_ALIGN.CENTER: cx = x + max(0, (w - lw) / 2)
            elif align == PP_ALIGN.RIGHT: cx = x + max(0, w - lw)
            else: cx = x
            maxs = max((s for _, s, _, _ in line), default=14)
            for ch, s, b, c in line:
                ax.text(cx, cy + lh - (lh - s * 1.30 / 72.0) - 0.10 * s / 72.0, ch, fontsize=s, color=c,
                        weight="bold" if b else "normal", family="Noto Sans SC")
                cx += char_w(ch, s, b)
            cy += lh
        cy += sa

def render(pptx_path, outdir):
    pres = Presentation(pptx_path)
    os.makedirs(outdir, exist_ok=True)
    sw, sh = pres.slide_width / EMU_IN, pres.slide_height / EMU_IN
    for idx, slide in enumerate(pres.slides):
        fig = plt.figure(figsize=(sw, sh), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, sw); ax.set_ylim(sh, 0); ax.axis("off")
        ax.add_patch(mpatches.Rectangle((0, 0), sw, sh, fc="white", ec="#999999", lw=1))
        for shp in slide.shapes:
            x, y = shp.left / EMU_IN, shp.top / EMU_IN
            w, h = shp.width / EMU_IN, shp.height / EMU_IN
            if shp.shape_type == 13:  # picture
                import io as _io
                img = plt.imread(_io.BytesIO(shp.image.blob))
                ax.imshow(img, extent=[x, x + w, y + h, y], aspect="auto", zorder=3)
            elif shp.has_table:
                tbl = shp.table
                nrows, ncols = len(tbl.rows), len(tbl.columns)
                colws = [c.width / EMU_IN for c in tbl.columns]
                rh = h / nrows
                yy = y
                for ri in range(nrows):
                    xx = x
                    for ci in range(ncols):
                        cell = tbl.cell(ri, ci)
                        fc = "#FFFFFF"
                        try:
                            if cell.fill.type is not None and cell.fill.fore_color.rgb:
                                fc = "#%02X%02X%02X" % tuple(cell.fill.fore_color.rgb)
                        except Exception: pass
                        ax.add_patch(mpatches.Rectangle((xx, yy), colws[ci], rh, fc=fc, ec="#CCCCCC", lw=0.6, zorder=2))
                        draw_textframe2(ax, cell.text_frame, xx + 0.04, yy, colws[ci] - 0.08, rh)
                        xx += colws[ci]
                    yy += rh
            elif shp.has_text_frame:
                fill = None
                try:
                    if shp.fill.type is not None and shp.fill.type == 1:
                        fill = "#%02X%02X%02X" % tuple(shp.fill.fore_color.rgb)
                except Exception: pass
                if fill:
                    ax.add_patch(mpatches.Rectangle((x, y), w, h, fc=fill, ec="none", zorder=1))
                if shp.text_frame.text.strip():
                    draw_textframe2(ax, shp.text_frame, x + 0.02, y, w - 0.04, h)
            else:
                try:
                    if shp.fill.type == 1:
                        fc = "#%02X%02X%02X" % tuple(shp.fill.fore_color.rgb)
                        ax.add_patch(mpatches.Rectangle((x, y), w, h, fc=fc, ec="none", zorder=1))
                except Exception: pass
        out = os.path.join(outdir, f"slide_{idx+1:02d}.png")
        fig.savefig(out, dpi=100); plt.close(fig)
    print("preview done:", outdir, len(pres.slides._sldIdLst), "slides")

if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
