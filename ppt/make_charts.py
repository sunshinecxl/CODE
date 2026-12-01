# -*- coding: utf-8 -*-
"""为组会 PPT 生成统一风格图表。数据来源:CODE/README.md 与 CODE/results/*.json(v3 口径)。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

fm.fontManager.addfont(os.path.expanduser("~/.fonts/NotoSansSC-Regular.otf"))
plt.rcParams.update({
    "font.family": "Noto Sans SC", "font.size": 13,
    "axes.unicode_minus": False, "axes.grid": True,
    "grid.alpha": 0.3, "figure.dpi": 200, "savefig.dpi": 200,
    "axes.edgecolor": "#444444", "axes.linewidth": 1.0,
})
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
BLUE, RED, GREEN, PURPLE, ORANGE, GRAY = "#2E86C1", "#C0392B", "#1E8449", "#7D3C98", "#D68910", "#666666"

K = list(range(1, 11))
# ---- 固定副本数 k=1..10(v3,10 种子;README 固定副本数—可用性研究) ----
SIM = [99.5923, 99.8949, 99.9450, 99.9627, 99.9719, 99.9777, 99.9815, 99.9839, 99.9858, 99.9872]
THEORY = [99.5931, 99.8916, 99.9429, 99.9621, 99.9718, 99.9776, 99.9814, 99.9841, 99.9861, 99.9876]
NOREP = [97.3608, 99.2406, 99.5997, 99.7387, 99.8097, 99.8519, 99.8796, 99.8991, 99.9134, 99.9244]
TTFT_MEAN = [97.9, 96.4, 96.2, 96.1, 96.1, 96.1, 96.1, 96.1, 96.0, 96.0]
TTFT_P99 = [457.3, 429.7, 426.9, 425.4, 424.8, 424.6, 424.3, 424.2, 423.9, 423.7]
WRITES_M = [1.794, 3.588, 5.382, 7.176, 8.970, 10.764, 12.557, 14.351, 16.145, 17.939]

# ---- A. 可用性损失率 vs k ----
fig, ax = plt.subplots(figsize=(8.6, 4.6))
ax.semilogy(K, [1 - v / 100 for v in NOREP], "x--", color=PURPLE, lw=1.8, ms=7, label="理论:无修复(悲观下界)")
ax.semilogy(K, [1 - v / 100 for v in SIM], "o-", color=RED, lw=2.2, ms=7, label="仿真实测(10 种子)")
ax.semilogy(K, [1 - v / 100 for v in THEORY], "s-", color=BLUE, lw=1.8, ms=6, label="理论:修复感知马尔可夫")
ax.axhline(1e-3, color=GRAY, ls="-.", lw=1.5)
ax.text(4.15, 8.15e-4, "99.9% 可用性优秀线", color=GRAY, fontsize=12)
ax.annotate("膝点 k=5\n边际收益 < 0.01pp", xy=(5, 1 - SIM[4] / 100), xytext=(5.6, 2.6e-3),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6), color=GREEN, fontsize=13, weight="bold")
ax.set_xlabel("固定副本数 k"); ax.set_ylabel("依赖损失率 1 − A(k)(对数轴)")
ax.set_xticks(K); ax.legend(loc="lower left", fontsize=11.5, framealpha=0.95)
fig.tight_layout(); fig.savefig(f"{OUT}/avail_vs_k.png"); plt.close(fig)

# ---- B. TTFT 与存储 vs k ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
a1.plot(K, TTFT_P99, "d--", color=ORANGE, lw=1.8, ms=6, label="P99")
a1.plot(K, TTFT_MEAN, "o-", color=RED, lw=2.2, ms=7, label="均值")
a1.set_xlabel("固定副本数 k"); a1.set_ylabel("TTFT (ms)")
a1.set_title("TTFT 随 k 几乎不变", fontsize=14)
a1.set_xticks(K); a1.set_ylim(0, 500); a1.legend(fontsize=12)
a1.annotate("k=3 → k=10:均值 96.2 → 96.0 ms", xy=(6.5, 130), color=GRAY, fontsize=12, ha="center")
a2.plot(K, WRITES_M, "s-", color=BLUE, lw=2.2, ms=7)
a2.fill_between(K, WRITES_M, alpha=0.12, color=BLUE)
a2.set_xlabel("固定副本数 k"); a2.set_ylabel("副本写入量(百万 chunk)")
a2.set_title("存储代价随 k 线性增长", fontsize=14)
a2.set_xticks(K)
a2.annotate("k=10 是 k=3 的 3.3 倍", xy=(10, 17.939), xytext=(4.15, 15.6),
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.6), color=RED, fontsize=13, weight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/ttft_storage_vs_k.png"); plt.close(fig)

# ---- C. 会话构成 + 轮次间隔 CDF ----
import csv
gaps = []
with open("/home/admin/cxl/CODE/results/wildchat_turn_gaps/gaps.csv") as f:
    for row in csv.DictReader(f):
        gaps.append(float(row["gap_seconds"]))
gaps = np.sort(np.array(gaps))
cdf = np.arange(1, len(gaps) + 1) / len(gaps) * 100

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1, 1.35]})
cats = ["会话数占比", "请求量占比"]
single = [60.4, 25.8]; multi = [39.6, 74.2]
b1 = a1.bar(cats, single, width=0.52, color=BLUE, label="单轮会话")
b2 = a1.bar(cats, multi, width=0.52, bottom=single, color=ORANGE, label="多轮会话")
for r, v in zip(b1, single):
    a1.text(r.get_x() + r.get_width() / 2, v / 2, f"{v}%", ha="center", va="center", color="white", fontsize=15, weight="bold")
for r, v, s in zip(b2, multi, single):
    a1.text(r.get_x() + r.get_width() / 2, s + v / 2, f"{v}%", ha="center", va="center", color="white", fontsize=15, weight="bold")
a1.set_ylim(0, 108); a1.set_ylabel("占比 (%)"); a1.legend(fontsize=12, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.09), frameon=False)
a1.set_title("60.4% 会话只有一轮(506,506 / 837,989)", fontsize=13.5)
a2.semilogx(gaps / 60.0, cdf, color=BLUE, lw=2.4)
a2.axvline(60, color=RED, ls="--", lw=1.8)
a2.text(66, 30, "1 小时", color=RED, fontsize=12.5)
a2.annotate("95.5% 的下一轮在 1 小时内", xy=(60, 95.53), xytext=(2.2, 72),
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.6), color=RED, fontsize=13, weight="bold")
med = np.median(gaps) / 60.0
a2.axvline(med, color=GREEN, ls=":", lw=1.8)
a2.text(med * 1.15, 8, f"中位数 {med:.1f} 分钟", color=GREEN, fontsize=12.5)
a2.set_xlabel("相邻轮次间隔(分钟,对数轴)"); a2.set_ylabel("累积占比 (%)")
a2.set_title("轮次间隔分布:下一轮“来得快”", fontsize=13.5)
a2.set_ylim(0, 102)
fig.tight_layout(); fig.savefig(f"{OUT}/session_stats.png"); plt.close(fig)

# ---- D. 动态多副本方案流程图 ----
fig, ax = plt.subplots(figsize=(11.6, 3.9)); ax.axis("off")
def box(x, y, w, h, text, fc, tc="white", fs=13, weight="bold"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", fc=fc, ec="#33333340", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, weight=weight)
def arrow(x1, y1, x2, y2, color="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22, lw=2.2, color=color))
box(0.01, 0.38, 0.155, 0.30, "本轮请求完成\nKV chunk 待写入", "#5D6D7E", fs=12.5)
box(0.225, 0.38, 0.20, 0.30, "特征提取\n轮次位置 / 间隔 /\n前缀长度 / 会话历史", BLUE, fs=12)
box(0.485, 0.38, 0.185, 0.30, "预测器\np = P(1 小时内\n有下一轮)", PURPLE, fs=12.5)
box(0.755, 0.66, 0.225, 0.26, "p ≥ a → 3 副本\n(高复用价值)", GREEN, fs=12.5)
box(0.755, 0.36, 0.225, 0.24, "b ≤ p < a → 2 副本", "#7D8F0F" if False else "#B7950B", fs=12.5)
box(0.755, 0.06, 0.225, 0.24, "p < b → 1 副本\n(大概率无下一轮)", RED, fs=12.5)
arrow(0.166, 0.53, 0.222, 0.53); arrow(0.426, 0.53, 0.482, 0.53)
arrow(0.671, 0.53, 0.752, 0.79); arrow(0.671, 0.53, 0.752, 0.48); arrow(0.671, 0.53, 0.752, 0.18)
ax.text(0.50, 0.955, "双阈值 (a, b) 在 validation 上选取,test 一次性评估", ha="center", fontsize=12.5, color=GRAY)
ax.text(0.50, 0.02, "预测器:LightGBM / MLP / LPC / WA      基线:固定 2 副本 / 固定 3 副本", ha="center", fontsize=12.5, color=GRAY)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(f"{OUT}/flow_dynamic.png"); plt.close(fig)

# ---- E. 六策略:存储节省 × 可用性 ----
STR = ["固定 2 副本", "MLP", "LPC", "LightGBM", "WA", "固定 3 副本"]
SAVING = [33.33, 20.72, 8.83, 8.66, 0.0, 0.0]
AVAIL = [99.895, 99.854, 99.942, 99.941, 99.944, 99.944]
PASS = [a >= 99.9 for a in AVAIL]
fig, ax = plt.subplots(figsize=(10.6, 4.6))
colors = [BLUE if p else RED for p in PASS]
bars = ax.bar(STR, SAVING, width=0.56, color=colors, alpha=0.88)
for r, v in zip(bars, SAVING):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=13, weight="bold",
            color="#222222")
ax.set_ylabel("存储节省(vs 固定 3 副本)%", fontsize=13)
ax.set_ylim(0, 38)
ax2 = ax.twinx()
ax2.plot(STR, AVAIL, "o-", color=ORANGE, lw=2.4, ms=10, label="可用性", zorder=5)
for i, (s, v) in enumerate(zip(STR, AVAIL)):
    ax2.annotate(f"{v:.2f}%", xy=(i, v), xytext=(0, 12), textcoords="offset points",
                 ha="center", fontsize=12.5, weight="bold", color=ORANGE)
ax2.axhline(99.9, color=RED, ls="--", lw=2)
ax2.text(4.62, 99.905, "99.9% 优秀线", color=RED, fontsize=12.5, weight="bold")
ax2.set_ylabel("可用性 (%)", color=ORANGE, fontsize=13)
ax2.tick_params(axis="y", colors=ORANGE)
ax2.set_ylim(99.80, 99.98); ax2.grid(False)
ax.set_title("柱 = 存储节省(蓝=可用性达标,红=不达标)   线 = 可用性", fontsize=13.5)
fig.tight_layout(); fig.savefig(f"{OUT}/strategy_tradeoff.png"); plt.close(fig)

# ---- F. 实验系统示意图 ----
fig, ax = plt.subplots(figsize=(6.2, 4.6)); ax.axis("off")
box2 = lambda x, y, w, h, t, fc, fs=11.5, tc="white": (ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", fc=fc, ec="#33333340")), ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=tc, fontsize=fs, weight="bold"))
box2(0.05, 0.74, 0.42, 0.20, "WildChat-1M trace\n83.8 万会话逐轮回放", BLUE, 11)
box2(0.55, 0.74, 0.40, 0.20, "DeepSeek-V4.1\ntokenizer 重算", PURPLE, 11)
box2(0.05, 0.40, 0.42, 0.20, "回放引擎\n命中率/可用性/TTFT", "#5D6D7E", 11)
box2(0.55, 0.40, 0.40, 0.20, "200 桶 × 20GB = 4TB\n贪心 top-k 放置", GREEN, 11)
box2(0.05, 0.06, 0.42, 0.20, "故障注入\n每小时随机清 2 桶", RED, 11)
box2(0.55, 0.06, 0.40, 0.20, "TTFT 校准\n8×H20 vLLM+LMCache", ORANGE, 11)
for (x1, y1, x2, y2) in [(0.47, 0.84, 0.54, 0.84), (0.26, 0.73, 0.26, 0.61), (0.47, 0.50, 0.54, 0.50), (0.26, 0.39, 0.26, 0.27), (0.75, 0.39, 0.75, 0.27)]:
    arrow(x1, y1, x2, y2)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
fig.tight_layout(); fig.savefig(f"{OUT}/setup_diagram.png"); plt.close(fig)

print("charts done:", os.listdir(OUT))

# ---- G. 可用性(%)随 k 折线 + 相邻档位相对提升分析(PPT 第 4 页) ----
AVAIL = SIM  # 99.5923 ... 99.9872(v3 主扫描,10 种子均值)
trans = [f"{k}→{k+1}" for k in range(1, 10)]
marg = [AVAIL[i + 1] - AVAIL[i] for i in range(9)]           # 边际提升(pp)
loss = [100.0 - v for v in AVAIL]
elim = [(1 - loss[i + 1] / loss[i]) * 100 for i in range(9)]  # 剩余损失消除率(%)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.8, 5.0), gridspec_kw={"width_ratios": [1.12, 1]})
# 左:可用性折线
a1.plot(K, AVAIL, "o-", color=BLUE, lw=2.6, ms=8, zorder=5)
a1.axhline(99.9, color=RED, ls="--", lw=1.8, zorder=2)
a1.text(9.85, 99.878, "99.9% 优秀线", color=RED, fontsize=12.5, ha="right", weight="bold")
a1.axvspan(3.5, 10.5, color=GRAY, alpha=0.08, zorder=1)
a1.text(7.0, 99.635, "k>3:提升微乎其微", color=GRAY, fontsize=13, ha="center")
for k, v in zip(K, AVAIL):
    off = (0, 10) if k % 2 == 1 else (0, -17)
    a1.annotate(f"{v:.3f}", xy=(k, v), xytext=off, textcoords="offset points",
                ha="center", fontsize=11.5, color="#222222",
                weight="bold" if k <= 3 else "normal")
a1.set_xlabel("固定副本数 k"); a1.set_ylabel("可用性 A(k)(%)")
a1.set_title("可用性随副本数单调上升,但迅速饱和", fontsize=14.5)
a1.set_xticks(K); a1.set_ylim(99.55, 100.05)
# 右:相邻档位边际提升(对数轴)+ 剩余损失消除率
a2.axvspan(3.5, 9.5, color=GRAY, alpha=0.08, zorder=1)
a2.semilogy(range(9), marg, "s-", color=BLUE, lw=2.4, ms=8, zorder=5)
for i, m in enumerate(marg):
    off, ha = ((10, 6), "left") if i == 0 else ((0, 9), "center")
    a2.annotate(f"+{m:.3f}", xy=(i, m), xytext=off, textcoords="offset points",
                ha=ha, fontsize=11.5, color="#222222", weight="bold" if i < 3 else "normal")
a2.text(8.55, 0.22, "消除剩余损失:\n1→2 : 74%\n2→3 : 48%\n3→4 : 32%",
        color=RED, fontsize=11.5, ha="right", va="top", weight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#FDF2F0", ec=RED, lw=0.8, alpha=0.92))
a2.axhline(0.01, color=ORANGE, ls="--", lw=1.8)
a2.text(3.55, 0.0123, "0.01pp ≈ 种子噪声级", color=ORANGE, fontsize=11, ha="left")
a2.text(3.62, 0.42, "膝点 k=5", color=GRAY, fontsize=11.5, ha="left", weight="bold")
a2.set_xticks(range(9)); a2.set_xticklabels(trans, fontsize=11)
a2.set_xlabel("副本数档位变化"); a2.set_ylabel("可用性边际提升(pp,对数轴)")
a2.set_title("相邻档位的相对提升逐级骤减", fontsize=14.5)
a2.set_ylim(0.001, 0.6); a2.set_xlim(-0.4, 9.4)
fig.tight_layout(); fig.savefig(f"{OUT}/avail_line_vs_k.png"); plt.close(fig)
print("avail_line_vs_k.png regenerated")
