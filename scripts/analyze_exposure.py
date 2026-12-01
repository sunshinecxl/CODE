#!/usr/bin/env python
"""分析三个 split 的故障暴露结构（只读诊断，解释可用性差异）。

核心量：
- 复用间隔（当前轮 - 同会话上一轮）：依赖 chunk 的最小暴露时长；
- 会话龄（当前轮 - 会话首轮）：最老依赖 chunk 的最大暴露时长；
- 每小时清 fail/N 桶的独立暴露模型下，r 副本 chunk 丢失全部副本的
  概率 ≈ [1-(1-q)^h]^r，q=fail/N=0.01，h=暴露小时数；
- 用暴露分布对 1/2/3 副本估计期望丢失率，与回放校准值对照。

用法: python scripts/analyze_exposure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import RESULTS_DIR
from src.trace.loader import REPLAY_COLUMNS, load_split
from src.trace.sessions import parse_time

Q = 2 / 200  # 每小时每桶被清概率（FAIL_BUCKETS_PER_HOUR / N_BUCKETS）


def _exposure_stats(records: list[dict]) -> dict:
    """统计热轮的复用间隔与会话龄分布（小时）。"""
    last_time: dict[int, float] = {}
    first_time: dict[int, float] = {}
    gaps = []       # 当前轮 - 上一轮（秒）
    ages = []       # 当前轮 - 首轮（秒）
    for record in records:
        root = int(record['session_root'])
        now = parse_time(record['request_time']).timestamp()
        if root in last_time:
            gaps.append(now - last_time[root])
            ages.append(now - first_time[root])
        else:
            first_time[root] = now
        last_time[root] = now
    gaps = np.asarray(gaps) / 3600.0
    ages = np.asarray(ages) / 3600.0

    def dist(values: np.ndarray) -> dict:
        if not len(values):
            return {}
        return {
            'p50': float(np.percentile(values, 50)),
            'p90': float(np.percentile(values, 90)),
            'p99': float(np.percentile(values, 99)),
            'mean': float(values.mean()),
            'max': float(values.max()),
        }

    # 独立暴露模型：暴露 h 小时的 r 副本 chunk 全丢概率
    def expected_loss(hours: np.ndarray, replicas: int) -> float:
        single = 1.0 - np.power(1.0 - Q, hours)   # 单副本 h 小时内至少被清一次
        return float(np.power(single, replicas).mean())

    return {
        'hot_turns': int(len(gaps)),
        'gap_hours': dist(gaps),
        'age_hours': dist(ages),
        # 用复用间隔（最小暴露）估计热轮依赖的期望丢失率
        'estimated_loss_by_replicas_gap': {
            str(r): expected_loss(gaps, r) for r in (1, 2, 3)},
        # 用会话龄（最大暴露）估计上限
        'estimated_loss_by_replicas_age': {
            str(r): expected_loss(ages, r) for r in (1, 2, 3)},
    }


def main() -> None:
    analysis = {}
    for split in ('train', 'validation', 'test'):
        records = load_split(split, columns=REPLAY_COLUMNS)
        times = [parse_time(r['request_time']) for r in records]
        hours = sorted({int((t - times[0]).total_seconds() // 3600) for t in times})
        roots = {int(r['session_root']) for r in records}
        stats = _exposure_stats(records)
        stats.update({
            'records': len(records),
            'sessions': len(roots),
            'time_start': str(times[0]),
            'time_end': str(times[-1]),
            'span_days': (times[-1] - times[0]).total_seconds() / 86400,
            'active_hours': len(hours),
            'requests_per_active_hour': len(records) / len(hours),
        })
        analysis[split] = stats
        print(f"{split}: {len(records):,} 条 / {len(roots):,} 会话 / "
              f"{stats['span_days']:.1f} 天 / {len(hours)} 有请求小时 / "
              f"复用间隔 p50={stats['gap_hours']['p50']:.2f}h "
              f"p90={stats['gap_hours']['p90']:.1f}h / "
              f"会话龄 p50={stats['age_hours']['p50']:.1f}h "
              f"p90={stats['age_hours']['p90']:.0f}h")
        print(f"  估计丢失率(按复用间隔): "
              f"{ {k: round(v, 6) for k, v in stats['estimated_loss_by_replicas_gap'].items()} }")
        print(f"  估计丢失率(按会话龄):   "
              f"{ {k: round(v, 6) for k, v in stats['estimated_loss_by_replicas_age'].items()} }")

    out = RESULTS_DIR / 'exposure_analysis.json'
    out.write_text(json.dumps(analysis, ensure_ascii=False, indent=2),
                   encoding='utf-8')
    print(f'\n已写入 {out}')


if __name__ == '__main__':
    main()
