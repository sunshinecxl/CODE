#!/usr/bin/env python3
"""WildChat-1M 请求时间分布统计。

数据源：ARRP-1/trace/WildChat-1M/wildchat_request_events.jsonl
每个请求 = 一轮 user-assistant 交互；request_time 为该轮 assistant 回复完成时间（UTC）。

输出：
  summary.json                        汇总指标（含采集中断区间）
  daily_requests.csv                  每日请求数 + 7 日滑动平均
  hourly_requests_utc.csv             一天内 24 小时请求数（UTC）
  hourly_requests_utc8.csv            一天内 24 小时请求数（UTC+8）
  wildchat_daily_requests.png         每日请求数折线图
  wildchat_hourly_requests.png        一天内各小时请求数分布图
  wildchat_daily_histogram.png        每日请求数直方图
  wildchat_request_time_overview.png  两图合一
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path('/home/admin/cxl')
DEFAULT_EVENTS = ROOT / 'ARRP-1/trace/WildChat-1M/wildchat_request_events.jsonl'
DEFAULT_OUT = ROOT / 'CODE/results/wildchat_time_stats'
CST = timezone(timedelta(hours=8))


def load_counts(path: Path):
    daily: Counter[date] = Counter()
    hourly_utc: Counter[int] = Counter()
    hourly_cst: Counter[int] = Counter()
    day_min: dict[date, datetime] = {}
    day_max: dict[date, datetime] = {}
    first = last = None
    total = 0
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            ts = datetime.fromisoformat(json.loads(line)['request_time'])
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            ts = ts.astimezone(timezone.utc)
            d = ts.date()
            daily[d] += 1
            hourly_utc[ts.hour] += 1
            hourly_cst[ts.astimezone(CST).hour] += 1
            total += 1
            if first is None or ts < first:
                first = ts
            if last is None or ts > last:
                last = ts
            if d not in day_min:
                day_min[d] = day_max[d] = ts
            else:
                if ts < day_min[d]:
                    day_min[d] = ts
                if ts > day_max[d]:
                    day_max[d] = ts
    return total, first, last, daily, hourly_utc, hourly_cst, day_min, day_max


def find_gaps(day_min: dict[date, datetime], day_max: dict[date, datetime], threshold_h: float = 12.0):
    """相邻活跃日之间的长空档（> threshold_h 小时）。"""
    gaps = []
    days = sorted(day_min)
    for prev, cur in zip(days, days[1:]):
        gap_h = (day_min[cur] - day_max[prev]).total_seconds() / 3600
        if gap_h > threshold_h:
            gaps.append({
                'after_utc': day_max[prev].isoformat(),
                'before_utc': day_min[cur].isoformat(),
                'gap_hours': round(gap_h, 2),
            })
    return gaps


def fmt_int(x) -> str:
    return f'{int(x):,}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--events', type=Path, default=DEFAULT_EVENTS)
    ap.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    (total, first, last, daily, hourly_utc, hourly_cst,
     day_min, day_max) = load_counts(args.events)

    # 补齐没有请求的日期，保证时间轴连续、均值口径覆盖整个观测窗口
    all_days = pd.date_range(first.date(), last.date(), freq='D').date
    daily_df = pd.DataFrame({
        'date': pd.to_datetime(list(all_days)),
        'requests': [daily.get(d, 0) for d in all_days],
    })
    daily_df['ma7'] = daily_df['requests'].rolling(7, min_periods=1).mean().round(1)
    daily_df.to_csv(args.out / 'daily_requests.csv', index=False)

    # UTC 小时分布
    hourly_utc_df = pd.DataFrame({
        'hour_utc': range(24),
        'requests': [hourly_utc.get(h, 0) for h in range(24)],
    })
    hourly_utc_df['share_pct'] = (100 * hourly_utc_df['requests'] / total).round(3)
    hourly_utc_df['avg_per_day'] = (hourly_utc_df['requests'] / len(all_days)).round(1)
    hourly_utc_df.to_csv(args.out / 'hourly_requests_utc.csv', index=False)

    # UTC+8 小时分布
    hourly_cst_df = pd.DataFrame({
        'hour_utc8': range(24),
        'requests': [hourly_cst.get(h, 0) for h in range(24)],
    })
    hourly_cst_df['share_pct'] = (100 * hourly_cst_df['requests'] / total).round(3)
    hourly_cst_df['avg_per_day'] = (hourly_cst_df['requests'] / len(all_days)).round(1)
    hourly_cst_df.to_csv(args.out / 'hourly_requests_utc8.csv', index=False)

    values = daily_df['requests'].tolist()
    n_days = len(values)
    active_values = [v for v in values if v > 0]
    peak_row = daily_df.loc[daily_df['requests'].idxmax()]
    low_active_row = daily_df[daily_df['requests'] > 0].nsmallest(1, 'requests').iloc[0]
    zero_days = [d.date().isoformat() for d in daily_df.loc[daily_df['requests'] == 0, 'date']]
    peak_hour_utc = int(hourly_utc_df.loc[hourly_utc_df['requests'].idxmax(), 'hour_utc'])
    low_hour_utc = int(hourly_utc_df.loc[hourly_utc_df['requests'].idxmin(), 'hour_utc'])
    peak_hour_cst = int(hourly_cst_df.loc[hourly_cst_df['requests'].idxmax(), 'hour_utc8'])
    low_hour_cst = int(hourly_cst_df.loc[hourly_cst_df['requests'].idxmin(), 'hour_utc8'])

    summary = {
        'source': str(args.events),
        'timezone_note': 'request_time 原始时间戳为 UTC；UTC+8 为北京时间口径',
        'requests_total': total,
        'first_request_utc': first.isoformat(),
        'last_request_utc': last.isoformat(),
        'span_days_inclusive': n_days,
        'span_hours': round((last - first).total_seconds() / 3600, 2),
        'daily': {
            'days': n_days,
            'active_days': len(active_values),
            'zero_request_days': zero_days,
            'mean_all_days': round(statistics.mean(values), 2),
            'mean_active_days': round(statistics.mean(active_values), 2),
            'median_all_days': statistics.median(values),
            'std_all_days': round(statistics.pstdev(values), 2),
            'min_active_day': int(low_active_row['requests']),
            'min_active_date': low_active_row['date'].date().isoformat(),
            'max_day': int(peak_row['requests']),
            'max_date': peak_row['date'].date().isoformat(),
            'top5': [
                {'date': r.date.date().isoformat(), 'requests': int(r.requests)}
                for r in daily_df.nlargest(5, 'requests').itertuples()
            ],
            'quantiles': {
                f'p{q}': round(float(daily_df['requests'].quantile(q / 100)), 1)
                for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)
            },
            'buckets': {
                '0': int((daily_df['requests'] == 0).sum()),
                '1-2000': int(((daily_df['requests'] > 0) & (daily_df['requests'] <= 2000)).sum()),
                '2001-4000': int(((daily_df['requests'] > 2000) & (daily_df['requests'] <= 4000)).sum()),
                '4001-6000': int(((daily_df['requests'] > 4000) & (daily_df['requests'] <= 6000)).sum()),
                '6001-8000': int(((daily_df['requests'] > 6000) & (daily_df['requests'] <= 8000)).sum()),
                '8001-10000': int(((daily_df['requests'] > 8000) & (daily_df['requests'] <= 10000)).sum()),
                '>10000': int((daily_df['requests'] > 10000).sum()),
            },
        },
        'hourly_utc': {
            'peak_hour': peak_hour_utc,
            'peak_requests': int(hourly_utc_df.loc[peak_hour_utc, 'requests']),
            'peak_share_pct': round(float(hourly_utc_df.loc[peak_hour_utc, 'share_pct']), 3),
            'low_hour': low_hour_utc,
            'low_requests': int(hourly_utc_df.loc[low_hour_utc, 'requests']),
            'low_share_pct': round(float(hourly_utc_df.loc[low_hour_utc, 'share_pct']), 3),
        },
        'hourly_utc8': {
            'peak_hour': peak_hour_cst,
            'peak_requests': int(hourly_cst_df.loc[peak_hour_cst, 'requests']),
            'peak_share_pct': round(float(hourly_cst_df.loc[peak_hour_cst, 'share_pct']), 3),
            'low_hour': low_hour_cst,
            'low_requests': int(hourly_cst_df.loc[low_hour_cst, 'requests']),
            'low_share_pct': round(float(hourly_cst_df.loc[low_hour_cst, 'share_pct']), 3),
        },
        'collection_gaps_over_12h': find_gaps(day_min, day_max),
    }
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # ---------- 绘图 ----------
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    mean_all = statistics.mean(values)

    def plot_daily(ax):
        ax.plot(daily_df['date'], daily_df['requests'], color='#7fb3d5', lw=0.9,
                label='Daily requests')
        ax.plot(daily_df['date'], daily_df['ma7'], color='#c0392b', lw=1.8,
                label='7-day moving average')
        ax.axhline(mean_all, color='#7f8c8d', ls='--', lw=0.9,
                   label=f'Mean ({mean_all:,.0f}/day)')
        zeros = daily_df[daily_df['requests'] == 0]
        ax.scatter(zeros['date'], zeros['requests'], color='black', s=16, zorder=5,
                   label='No requests')
        ax.set_title('WildChat-1M: requests per day (UTC)')
        ax.set_ylabel('Requests')
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.grid(axis='y', alpha=0.3)
        ax.legend(frameon=False, loc='upper right', ncol=4)
        ax.annotate(f"max {fmt_int(peak_row['requests'])}\n{peak_row['date'].date()}",
                    xy=(peak_row['date'], peak_row['requests']),
                    xytext=(10, 12), textcoords='offset points', fontsize=8, color='#c0392b')
        ax.annotate(f"min active {fmt_int(low_active_row['requests'])}\n"
                    f"{low_active_row['date'].date()}",
                    xy=(low_active_row['date'], low_active_row['requests']),
                    xytext=(14, 26), textcoords='offset points', fontsize=8, color='#7f8c8d')

    def plot_hourly(ax):
        colors = ['#c0392b' if h == peak_hour_utc else '#7fb3d5' for h in range(24)]
        bars = ax.bar(hourly_utc_df['hour_utc'], hourly_utc_df['requests'],
                      color=colors, width=0.82)
        ax.set_title('WildChat-1M: requests by hour of day (UTC)')
        ax.set_xlabel('Hour of day (UTC)')
        ax.set_ylabel('Requests')
        ax.set_xticks(range(24))
        ax.grid(axis='y', alpha=0.3)
        for b, share in zip(bars, hourly_utc_df['share_pct']):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + total * 0.0015,
                    f'{share:.1f}%', ha='center', va='bottom', fontsize=6.8)
        ax.set_ylim(0, hourly_utc_df['requests'].max() * 1.14)

    fig, ax = plt.subplots(figsize=(14, 5.2))
    plot_daily(ax)
    ax.set_xlabel('Date (UTC)')
    fig.tight_layout()
    fig.savefig(args.out / 'wildchat_daily_requests.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    plot_hourly(ax)
    fig.tight_layout()
    fig.savefig(args.out / 'wildchat_hourly_requests.png', dpi=160)
    plt.close(fig)

    # 每日请求数直方图（0 单独一档，其余 500 一档）
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bins = [0, 1] + list(range(500, 12501, 500))
    ax.hist(daily_df['requests'], bins=bins, color='#7fb3d5', edgecolor='white', lw=0.5)
    ax.axvline(statistics.mean(values), color='#c0392b', ls='--', lw=1.2,
               label=f'Mean ({mean_all:,.0f})')
    ax.axvline(statistics.median(values), color='#7f8c8d', ls=':', lw=1.2,
               label=f'Median ({statistics.median(values):,.0f})')
    ax.set_title('WildChat-1M: distribution of daily request counts (UTC)')
    ax.set_xlabel('Requests per day')
    ax.set_ylabel('Number of days')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / 'wildchat_daily_histogram.png', dpi=160)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9.6),
                                   gridspec_kw={'height_ratios': [1.5, 1]})
    plot_daily(ax1)
    ax1.set_xlabel('Date (UTC)')
    plot_hourly(ax2)
    fig.tight_layout()
    fig.savefig(args.out / 'wildchat_request_time_overview.png', dpi=160)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
