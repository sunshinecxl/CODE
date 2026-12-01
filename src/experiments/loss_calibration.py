"""用基线回放实测校准各副本级的 chunk 依赖丢失率。

阈值选择器（src/predictors/thresholds.select_thresholds）需要
"r 副本 chunk 在故障下的丢失概率"。单次故障事件的解析近似
（1: 1%，2: 1/19900，3: 0）忽略了多小时多次暴露与修复窗口，
比实测乐观约 26 倍，会把阈值推向全 2 副本、实测可用性跌破 SLA。

本模块在指定 split（应为 validation，避免 test 泄漏）上跑
fixed_1/2/3 基线回放：fixed_r 策略的全部依赖 chunk 都是 r 副本，
其 chunk 依赖粒度不可用率即为 r 副本级的实测丢失率
（隐式包含多小时暴露、修复窗口与依赖粒度的全部影响）。
"""
from __future__ import annotations

from statistics import fmean

from src.experiments.replay import ReplayExperiment
from src.storage.replica_policy import FixedReplicaPolicy


def calibrate_loss_rates(
    records: list[dict],
    seeds,
    *,
    n_buckets: int,
    bucket_capacity_bytes: int,
    chunk_tokens: int,
    chunk_byte_size: int,
    failure_per_hour: int,
    max_context_tokens: int,
) -> dict:
    """对 1/2/3 副本基线各回放 len(seeds) 次，返回校准丢失率。

    Args:
        records: 回放用逐轮记录（validation split，字段同回放要求）。
        seeds: 故障种子序列；多种子取均值降低噪声。
        其余参数: 与 ReplayExperiment 一致（TTFT 参数不影响可用性，
            这里传占位值）。

    Returns:
        {
          'loss_by_replicas': {r: 1 - availability_mean}，r ∈ {1,2,3}；
          'availability_by_replicas': {r: [逐种子可用性]}；
        }
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError('seeds 不能为空')
    loss: dict[int, float] = {}
    availability: dict[int, list[float]] = {}
    for replicas in (1, 2, 3):
        per_seed = []
        for seed in seeds:
            result = ReplayExperiment(
                records,
                FixedReplicaPolicy(replicas),
                n_buckets=n_buckets,
                bucket_capacity_bytes=bucket_capacity_bytes,
                chunk_tokens=chunk_tokens,
                chunk_byte_size=chunk_byte_size,
                failure_per_hour=failure_per_hour,
                failure_seed=seed,
                max_context_tokens=max_context_tokens,
                # TTFT 参数不影响可用性统计，传占位值
                prefill_tokens_per_second=1.0,
                load_seconds_per_chunk=0.0,
            ).run()
            per_seed.append(float(result['availability']))
        availability[replicas] = per_seed
        loss[replicas] = 1.0 - fmean(per_seed)
    return {
        'loss_by_replicas': loss,
        'availability_by_replicas': availability,
    }
