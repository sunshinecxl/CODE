"""TTFT 逐请求样本的统计聚合（固定副本数-TTFT 研究专用）。

ReplayExperiment(collect_ttft_samples=True) 逐请求记录 TTFT 样本（秒），
本模块把同一副本数 k 的多种子样本池化，计算均值与
P50/P80/P90/P95/P99 经验分位数（线性插值，与 numpy 默认 method 一致）。

口径说明：
- 池化 = 合并全部种子的全部已处理请求后取分位数（真实经验分布），
  而非"每种子先算分位数再平均"（后者会抹平尾部）；
- 冷请求 = 会话首个被处理的轮次（必然全量 prefill），热请求 = 其余轮次；
  两者分开给均值，便于解读池化分布的双峰结构。
"""
from __future__ import annotations

from array import array

DEFAULT_QUANTILES = (50, 80, 90, 95, 99)


def percentile_stats(samples, quantiles=DEFAULT_QUANTILES) -> dict:
    """计算样本的均值与经验分位数（线性插值）。

    Args:
        samples: 数值序列（list / array / ndarray 均可），单位秒。
        quantiles: 分位点（0~100）。

    Returns:
        {'n', 'mean_seconds', 'p{q}_seconds', ...}；空样本抛 ValueError。
    """
    import numpy as np
    if len(samples) == 0:
        raise ValueError('samples 不能为空')
    arr = np.asarray(samples, dtype=np.float64)
    stats = {'n': int(arr.size), 'mean_seconds': float(arr.mean())}
    for q in quantiles:
        stats[f'p{q}_seconds'] = float(np.percentile(arr, q))
    return stats


def summarize_ttft_runs(runs, quantiles=DEFAULT_QUANTILES) -> dict:
    """把同一 k 的多种子回放结果池化，输出 TTFT 汇总统计。

    runs 中每个结果须含 ttft_samples / cold_ttft_samples /
    hot_ttft_samples / ttft_mean_seconds（即 collect_ttft_samples=True
    的回放结果）。分位数在池化样本上计算；另附逐种子均值的 min/max
    （呈现种子间离散度）与冷/热请求均值。
    """
    if not runs:
        raise ValueError('runs 不能为空')
    pooled: array = array('d')
    cold: array = array('d')
    hot: array = array('d')
    seed_means: list[float] = []
    for result in runs:
        pooled.extend(result['ttft_samples'])
        cold.extend(result['cold_ttft_samples'])
        hot.extend(result['hot_ttft_samples'])
        seed_means.append(float(result['ttft_mean_seconds']))
    stats = percentile_stats(pooled, quantiles)
    stats['seed_mean_min_seconds'] = min(seed_means)
    stats['seed_mean_max_seconds'] = max(seed_means)
    stats['cold_requests'] = len(cold)
    stats['hot_requests'] = len(hot)
    stats['cold_mean_seconds'] = sum(cold) / len(cold) if cold else 0.0
    stats['hot_mean_seconds'] = sum(hot) / len(hot) if hot else 0.0
    return stats
