#!/usr/bin/env python3
"""WildChat-1M 单轮/多轮会话与多轮相邻轮次间隔统计。

口径：
  - 会话 = 由 parentchatID 串起来的请求链；根请求 parentchatID 为空。
  - 单轮会话 = 链长 1；多轮会话 = 链长 >= 2。
  - 相邻轮次间隔 = 同一会话内下一轮 request_time - 上一轮 request_time。
    request_time 是 assistant 回复完成时间，因此该间隔 =
    用户思考时间 + 下一轮生成时间，略大于真实空闲/复用间隔。
  - 秒级精度；负间隔不应存在，若出现会单独报告。

输出目录默认 CODE/results/wildchat_turn_gaps/。
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path('/home/admin/cxl')
DEFAULT_EVENTS = ROOT / 'ARRP-1/trace/WildChat-1M/wildchat_request_events.jsonl'
DEFAULT_OUT = ROOT / 'CODE/results/wildchat_turn_gaps'


def iso(epoch: int) -> str:
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat()


def human(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f'{seconds:.3g} s'
    if seconds < 3600:
        return f'{seconds / 60:.2f} min'
    if seconds < 86400:
        return f'{seconds / 3600:.2f} h'
    return f'{seconds / 86400:.2f} d'


def stats_block(values: np.ndarray) -> dict:
    """返回指定分位数与常规统计量。"""
    v = np.asarray(values, dtype=np.float64)
    q = np.percentile(v, [50, 80, 90, 95, 99, 99.9])
    out = {
        'n': int(len(v)),
        'min_s': float(v.min()),
        'max_s': float(v.max()),
        'mean_s': float(v.mean()),
        'median_s': float(np.median(v)),
        'p50_s': float(q[0]),
        'p80_s': float(q[1]),
        'p90_s': float(q[2]),
        'p95_s': float(q[3]),
        'p99_s': float(q[4]),
        'p99_9_s': float(q[5]),
        'std_s': float(v.std(ddof=0)),
    }
    out['human'] = {k.replace('_s', ''): human(out[k]) for k in
                    ('min_s', 'max_s', 'mean_s', 'median_s', 'p50_s',
                     'p80_s', 'p90_s', 'p95_s', 'p99_s', 'p99_9_s')}
    return out


def load_chains(path: Path):
    events: dict[int, dict] = {}
    children: dict[int, list[int]] = defaultdict(list)
    roots: list[int] = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            tid = r['turn_identifier']
            events[tid] = r
            if r['parentchatID'] is None:
                roots.append(tid)
            else:
                children[r['parentchatID']].append(tid)
    return events, children, roots


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', type=Path, default=DEFAULT_EVENTS)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    events, children, roots = load_chains(args.events)

    turn_counts: Counter[int] = Counter()
    gaps: list[int] = []
    conv_rows = []
    conv_medians: list[float] = []
    conv_means: list[float] = []
    negative = 0
    zero = 0
    max_info = None
    min_info = None
    max_gap = -1
    min_gap = 10**18
    # 逐间隔明细（一次遍历内收集，供 gaps.csv 使用）
    g_root, g_idx, g_sec = [], [], []
    g_prev_id, g_next_id, g_prev_t, g_next_t = [], [], [], []

    for root in roots:
        chain = [root]
        cur = root
        while children.get(cur):
            nxt = children[cur]
            if len(nxt) != 1:
                raise ValueError(f'非唯一子节点: {cur} -> {nxt}')
            cur = nxt[0]
            chain.append(cur)
        turns = len(chain)
        turn_counts[turns] += 1
        if turns < 2:
            continue

        ts = [int(datetime.fromisoformat(events[t]['request_time']).timestamp()) for t in chain]
        g = np.diff(np.asarray(ts, dtype=np.int64))
        negative += int((g < 0).sum())
        zero += int((g == 0).sum())
        gaps.extend(int(x) for x in g)
        conv_medians.append(float(np.median(g)))
        conv_means.append(float(g.mean()))

        # 逐会话汇总
        conv_rows.append({
            'root_turn_identifier': root,
            'turns': turns,
            'gaps': turns - 1,
            'mean_gap_s': round(float(g.mean()), 3),
            'median_gap_s': float(np.median(g)),
            'min_gap_s': int(g.min()),
            'max_gap_s': int(g.max()),
            'p90_gap_s': round(float(np.percentile(g, 90)), 3),
        })

        # 全局极值定位
        for i, x in enumerate(g):
            x = int(x)
            g_root.append(root)
            g_idx.append(i + 1)
            g_sec.append(x)
            g_prev_id.append(chain[i])
            g_next_id.append(chain[i + 1])
            g_prev_t.append(iso(ts[i]))
            g_next_t.append(iso(ts[i + 1]))
            if x > max_gap:
                max_gap = x
                max_info = {
                    'gap_s': x,
                    'root_turn_identifier': root,
                    'gap_index': i + 1,
                    'prev_turn_identifier': chain[i],
                    'next_turn_identifier': chain[i + 1],
                    'prev_time_utc': iso(ts[i]),
                    'next_time_utc': iso(ts[i + 1]),
                    'conversation_turns': turns,
                }
            if x < min_gap:
                min_gap = x
                min_info = {
                    'gap_s': x,
                    'root_turn_identifier': root,
                    'gap_index': i + 1,
                    'prev_turn_identifier': chain[i],
                    'next_turn_identifier': chain[i + 1],
                    'prev_time_utc': iso(ts[i]),
                    'next_time_utc': iso(ts[i + 1]),
                    'conversation_turns': turns,
                }

    gaps_arr = np.asarray(gaps, dtype=np.int64)
    single = int(turn_counts[1])
    multi = int(sum(v for k, v in turn_counts.items() if k >= 2))
    conversations = int(sum(turn_counts.values()))
    assert conversations == len(roots)
    assert sum(turn_counts[k] for k in turn_counts if k >= 2) == len(conv_rows)

    # ---- 全量 / 截尾统计 ----
    raw = stats_block(gaps_arr)
    within_1h = stats_block(gaps_arr[gaps_arr <= 3600])
    within_24h = stats_block(gaps_arr[gaps_arr <= 86400])

    # ---- 每会话等权统计（稳健性对比）----
    per_conv_median = stats_block(np.asarray(conv_medians))
    per_conv_mean = stats_block(np.asarray(conv_means))

    # ---- 输出 CSV ----
    turn_df = pd.DataFrame(
        [{'turns': k, 'conversations': int(v), 'share_pct': round(100 * v / conversations, 4)}
         for k, v in sorted(turn_counts.items())]
    )
    turn_df.to_csv(args.out / 'conversation_turn_counts.csv', index=False)

    gap_df = pd.DataFrame({
        'root_turn_identifier': g_root,
        'gap_index': g_idx,
        'gap_seconds': g_sec,
        'prev_turn_identifier': g_prev_id,
        'next_turn_identifier': g_next_id,
        'prev_time_utc': g_prev_t,
        'next_time_utc': g_next_t,
    })
    gap_df['gap_human'] = [human(x) for x in gaps_arr]
    gap_df.to_csv(args.out / 'gaps.csv', index=False)

    pd.DataFrame(conv_rows).to_csv(args.out / 'conversation_gap_summary.csv', index=False)

    summary = {
        'source': str(args.events),
        'definition': {
            'conversation': '由 parentchatID 串联的请求链；根请求 parentchatID 为空',
            'single_turn': '链长 == 1',
            'multi_turn': '链长 >= 2',
            'gap': '同一会话内下一轮 request_time - 上一轮 request_time；'
                   'request_time 为 assistant 回复完成时间，因此间隔包含用户思考与下一轮生成时间',
        },
        'conversations_total': conversations,
        'single_turn_conversations': single,
        'single_turn_share_pct': round(100 * single / conversations, 4),
        'multi_turn_conversations': multi,
        'multi_turn_share_pct': round(100 * multi / conversations, 4),
        'gaps_total': int(len(gaps_arr)),
        'gaps_per_multi_turn_conversation_mean': round(len(gaps_arr) / multi, 4),
        'negative_gaps': negative,
        'zero_gaps': zero,
        'raw': raw,
        'within_1h': within_1h,
        'within_24h': within_24h,
        'per_conversation_median': per_conv_median,
        'per_conversation_mean': per_conv_mean,
        'max_gap_info': max_info,
        'min_gap_info': min_info,
        'counts': {
            'gaps_gt_1h': int((gaps_arr > 3600).sum()),
            'gaps_gt_24h': int((gaps_arr > 86400).sum()),
            'gaps_gt_7d': int((gaps_arr > 7 * 86400).sum()),
            'gaps_gt_30d': int((gaps_arr > 30 * 86400).sum()),
        },
    }
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # ---- 图：直方图 + CDF ----
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    x = np.log10(gaps_arr.astype(np.float64) + 1.0)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9))

    bins = np.linspace(0, np.ceil(x.max()), 90)
    ax1.hist(x, bins=bins, color='#7fb3d5', edgecolor='white', lw=0.3)
    ax1.set_yscale('log')
    ax1.set_title('WildChat-1M: adjacent-turn gap distribution (multi-turn conversations)')
    ax1.set_xlabel('Gap between consecutive request_time values')
    ax1.set_ylabel('Gap count (log scale)')
    tick_pos = [0, np.log10(60), np.log10(3600), np.log10(86400),
                np.log10(7 * 86400), np.log10(30 * 86400)]
    tick_lab = ['0 s', '1 min', '1 h', '1 d', '7 d', '30 d']
    ax1.set_xticks(tick_pos)
    ax1.set_xticklabels(tick_lab)
    ax1.grid(axis='y', alpha=0.3)
    pct = {p: float(np.percentile(gaps_arr, p)) for p in (50, 80, 90, 95, 99)}
    handles = [Line2D([0], [0], color='#c0392b', ls='--', lw=0.9,
                      label=f'P{p}: {human(v)}') for p, v in pct.items()]
    for v in pct.values():
        ax1.axvline(np.log10(v + 1), color='#c0392b', ls='--', lw=0.8, alpha=0.7)
    ax1.legend(handles=handles, frameon=False, fontsize=7, loc='upper right')

    sv = np.sort(gaps_arr.astype(np.float64))
    cdf = np.arange(1, len(sv) + 1) / len(sv)
    ax2.plot(np.log10(sv + 1), cdf, color='#2874a6', lw=1.4)
    ax2.set_title('CDF of adjacent-turn gaps')
    ax2.set_xlabel('Gap')
    ax2.set_ylabel('Cumulative share')
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels(tick_lab)
    ax2.set_ylim(0, 1.01)
    ax2.grid(alpha=0.3)
    for p, v in pct.items():
        ax2.axvline(np.log10(v + 1), color='#c0392b', ls='--', lw=0.7, alpha=0.6)
        ax2.axhline(p / 100, color='#7f8c8d', ls=':', lw=0.6, alpha=0.6)
    ax2.legend(handles=handles, frameon=False, fontsize=7, loc='upper left')

    fig.tight_layout()
    fig.savefig(args.out / 'wildchat_turn_gap_distribution.png', dpi=160)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
