#!/usr/bin/env python3
"""WildChat-1M 到达率（req/s）统计。

口径：
  - 每个请求 = 一轮 user-assistant 交互；
  - request_time = assistant 回复完成时间（秒级精度），UTC；
  - 这里统计的是“请求到达/完成速率”，不是 in-flight 并发数；
    真正的并发数需要请求时延，数据集中没有。

输出：
  summary.json                  汇总指标
  peak_windows.csv              1s/10s/1min/5min/1h/1d 窗口峰值
  per_second_distribution.csv   每秒请求数分布
  hourly_rates.csv              逐小时请求数与 req/s
  daily_rates.csv               逐日请求数、平均 req/s、日内峰值
  wildchat_hourly_rate.png      逐小时 req/s 折线图
  wildchat_rate_scales.png      多时间尺度峰值 + 逐日速率
  wildchat_second_distribution.png 每秒请求数分布
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('/home/admin/cxl')
DEFAULT_EVENTS = ROOT / 'ARRP-1/trace/WildChat-1M/wildchat_request_events.jsonl'
DEFAULT_OUT = ROOT / 'CODE/results/wildchat_rate_stats'


def load_epochs(path: Path) -> np.ndarray:
    out = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            ts = datetime.fromisoformat(json.loads(line)['request_time'])
            out.append(int(ts.timestamp()))
    return np.asarray(out, dtype=np.int64)


def iso(epoch: int) -> str:
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat()


def peak_window(c: np.ndarray, csum: np.ndarray, t0: int, w: int):
    if w == 1:
        i = int(c.argmax())
        total = int(c[i])
    else:
        sums = csum[w:] - csum[:-w]
        i = int(sums.argmax())
        total = int(sums[i])
    return {
        'window_seconds': w,
        'window': {1: '1s', 10: '10s', 60: '1min', 300: '5min',
                   3600: '1h', 86400: '1d'}.get(w, f'{w}s'),
        'peak_requests_in_window': total,
        'peak_req_per_s': round(total / w, 4),
        'start_utc': iso(t0 + i),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', type=Path, default=DEFAULT_EVENTS)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    epochs = load_epochs(args.events)
    t0, t1 = int(epochs.min()), int(epochs.max())
    span_s = t1 - t0 + 1
    total = len(epochs)
    c = np.bincount(epochs - t0, minlength=span_s).astype(np.int64)
    csum = np.concatenate(([0], np.cumsum(c)))

    # ---- 多时间尺度峰值 ----
    windows = [1, 10, 60, 300, 3600, 86400]
    peaks = [peak_window(c, csum, t0, w) for w in windows]
    pd.DataFrame(peaks).to_csv(args.out / 'peak_windows.csv', index=False)

    # ---- 每秒请求数分布 ----
    hist = np.bincount(c)
    dist = pd.DataFrame({
        'requests_in_second': np.arange(len(hist)),
        'seconds': hist,
        'share_pct': (100 * hist / span_s).round(6),
    })
    dist.to_csv(args.out / 'per_second_distribution.csv', index=False)

    # ---- 时钟对齐的分钟/小时聚合（去掉首尾不完整桶） ----
    minute_counts = np.bincount(
        epochs // 60 - t0 // 60,
        minlength=(t1 // 60 - t0 // 60 + 1),
    ).astype(np.int64)
    hour_counts = np.bincount(
        epochs // 3600 - t0 // 3600,
        minlength=(t1 // 3600 - t0 // 3600 + 1),
    ).astype(np.int64)
    minute_complete = minute_counts[1:-1]
    hour_complete = hour_counts[1:]

    hour_epochs = (np.arange(len(hour_counts)) + t0 // 3600) * 3600
    hourly_df = pd.DataFrame({
        'hour_utc': [iso(x) for x in hour_epochs],
        'requests': hour_counts,
        'req_per_s': (hour_counts / 3600).round(6),
    })
    hourly_df.to_csv(args.out / 'hourly_rates.csv', index=False)

    # ---- 按 UTC 自然日聚合 ----
    day_idx = (epochs.astype('datetime64[s]').astype('datetime64[D]')
               - epochs.astype('datetime64[s]').astype('datetime64[D]').min()).astype(np.int64)
    daily_counts = np.bincount(day_idx).astype(np.int64)
    first_day = datetime.fromtimestamp(t0, tz=timezone.utc).date()
    all_days = pd.date_range(first_day, datetime.fromtimestamp(t1, tz=timezone.utc).date(), freq='D')
    assert len(all_days) == len(daily_counts)

    daily_rows = []
    for k, day in enumerate(all_days):
        start = int(day.timestamp())
        end = start + 86400
        lo = max(start, t0)
        hi = min(end, t1 + 1)
        seg = c[lo - t0: hi - t0]
        day_max_1s = int(seg.max()) if len(seg) else 0
        if len(seg) >= 60:
            seg_cs = np.concatenate(([0], np.cumsum(seg)))
            seg_60 = seg_cs[60:] - seg_cs[:-60]
            day_max_60 = int(seg_60.max()) / 60
        else:
            day_max_60 = day_max_1s
        daily_rows.append({
            'date': day.date().isoformat(),
            'requests': int(daily_counts[k]),
            'mean_req_per_s': round(int(daily_counts[k]) / 86400, 6),
            'max_1s': day_max_1s,
            'max_1min_avg_req_per_s': round(day_max_60, 4),
        })
    daily_df = pd.DataFrame(daily_rows)
    daily_df.to_csv(args.out / 'daily_rates.csv', index=False)

    # ---- 汇总 ----
    def q(a, p):
        return float(np.percentile(a, p))

    active = c[c > 0]
    energy = float(np.square(c).sum())
    summary = {
        'source': str(args.events),
        'note': 'req/s 为请求完成速率；in-flight 并发数需额外时延数据',
        'first_request_utc': iso(t0),
        'last_request_utc': iso(t1),
        'span_seconds': span_s,
        'requests_total': total,
        'mean_req_per_s_overall': round(total / span_s, 6),
        'mean_req_per_s_active_seconds': round(float(active.mean()), 6),
        'active_seconds': int(len(active)),
        'active_seconds_pct': round(100 * len(active) / span_s, 3),
        'zero_seconds_pct': round(100 * (span_s - len(active)) / span_s, 3),
        'per_second_max': int(c.max()),
        'per_second_distribution': {
            str(i): int(hist[i]) for i in range(len(hist))
        },
        'minute': {
            'bins': int(len(minute_complete)),
            'mean_requests': round(float(minute_complete.mean()), 2),
            'mean_req_per_s': round(float(minute_complete.mean()) / 60, 6),
            'p50_requests': q(minute_complete, 50),
            'p95_requests': q(minute_complete, 95),
            'p99_requests': q(minute_complete, 99),
            'max_requests': int(minute_complete.max()),
            'max_req_per_s': round(int(minute_complete.max()) / 60, 4),
        },
        'hour': {
            'bins': int(len(hour_complete)),
            'mean_requests': round(float(hour_complete.mean()), 2),
            'mean_req_per_s': round(float(hour_complete.mean()) / 3600, 6),
            'p50_requests': q(hour_complete, 50),
            'p95_requests': q(hour_complete, 95),
            'p99_requests': q(hour_complete, 99),
            'max_requests': int(hour_counts.max()),
            'max_req_per_s': round(int(hour_counts.max()) / 3600, 4),
            'cv': round(float(hour_complete.std() / hour_complete.mean()), 4),
        },
        'day': {
            'days': int(len(daily_counts)),
            'mean_req_per_s': round(float(daily_counts.mean()) / 86400, 6),
            'p50_req_per_s': round(q(daily_counts, 50) / 86400, 6),
            'p95_req_per_s': round(q(daily_counts, 95) / 86400, 6),
            'p99_req_per_s': round(q(daily_counts, 99) / 86400, 6),
            'max_req_per_s': round(int(daily_counts.max()) / 86400, 6),
            'cv': round(float(daily_counts.std() / daily_counts.mean()), 4),
        },
        'peak_windows': peaks,
    }
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # ---- 图 1：逐小时 req/s ----
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    hours_dt = pd.to_datetime(hourly_df['hour_utc'], utc=True)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(hours_dt, hourly_df['req_per_s'], color='#2874a6', lw=0.8, label='Hourly mean req/s')
    ax.axhline(total / span_s, color='#c0392b', ls='--', lw=1,
               label=f'Overall mean ({total / span_s:.4f} req/s)')
    peak_h = int(hourly_df['req_per_s'].idxmax())
    ax.scatter([hours_dt[peak_h]], [hourly_df.loc[peak_h, 'req_per_s']], color='#c0392b', s=22)
    ax.annotate(f"peak {hourly_df.loc[peak_h, 'req_per_s']:.3f} req/s\n"
                f"{hours_dt[peak_h].strftime('%Y-%m-%d %H:%M')} UTC",
                xy=(hours_dt[peak_h], hourly_df.loc[peak_h, 'req_per_s']),
                xytext=(-12, -32), textcoords='offset points', fontsize=8, ha='right', color='#c0392b')
    ax.set_title('WildChat-1M: hourly request rate (UTC)')
    ax.set_xlabel('Time (UTC)')
    ax.set_ylabel('Requests per second')
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.grid(axis='y', alpha=0.3)
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(args.out / 'wildchat_hourly_rate.png', dpi=160)
    plt.close(fig)

    # ---- 图 2：多时间尺度峰值 + 逐日速率 ----
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.8),
                                   gridspec_kw={'height_ratios': [1, 1.15]})
    labels = [p['window'] for p in peaks]
    vals = [p['peak_req_per_s'] for p in peaks]
    bars = ax1.bar(labels, vals, color='#5dade2')
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.04, f'{v:.3g}', ha='center', va='bottom', fontsize=8)
    ax1.set_yscale('log')
    ax1.set_title('Peak sustained request rate by window')
    ax1.set_ylabel('req/s (log scale)')
    ax1.grid(axis='y', alpha=0.3, which='both')
    ax1.set_ylim(min(vals) * 0.55, max(vals) * 2.0)

    days_dt = pd.to_datetime(daily_df['date'])
    ax2.plot(days_dt, daily_df['mean_req_per_s'], color='#2874a6', lw=0.9,
             label='Daily mean req/s')
    ax2.plot(days_dt, daily_df['max_1min_avg_req_per_s'], color='#e59866', lw=0.6,
             alpha=0.85, label='Daily peak 1-min avg req/s')
    ax2.set_title('Daily request rate (UTC)')
    ax2.set_ylabel('req/s')
    ax2.xaxis.set_major_locator(mdates.MonthLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax2.set_xlabel('Date (UTC)')
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(frameon=False, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(args.out / 'wildchat_rate_scales.png', dpi=160)
    plt.close(fig)

    # ---- 图 3：每秒请求数分布 ----
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = dist['requests_in_second'].to_numpy()
    ys = dist['seconds'].to_numpy()
    bars = ax.bar(xs, np.maximum(ys, 0.5), color='#7fb3d5')
    ax.set_yscale('log')
    ax.set_title('Distribution of requests per second')
    ax.set_xlabel('Requests in the same second')
    ax.set_ylabel('Seconds (log scale)')
    ax.set_xticks(xs)
    ax.grid(axis='y', alpha=0.3, which='both')
    for b, y in zip(bars, ys):
        if y > 0:
            ax.text(b.get_x() + b.get_width() / 2, y * 1.35, f'{int(y):,}',
                    ha='center', va='bottom', fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / 'wildchat_second_distribution.png', dpi=160)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
