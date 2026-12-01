"""实验 runner：加载 trace、执行多种子回放并汇总指标。

设计要点：
1. 与策略实现解耦：只依赖 replica_policy.replica_count(context) 接口；
2. 多种子共享同一份加载好的 trace，避免重复 IO；
3. 结果逐 run 写入 results/ 目录的 JSON，便于断点审计与 README 生成。
"""
from __future__ import annotations

from statistics import fmean
from typing import Iterable

from src.common.config import (
    BUCKET_CAPACITY_BYTES,
    CHUNK_TOKENS,
    FAILURE_SEEDS,
    FAIL_BUCKETS_PER_HOUR,
    LOAD_SECONDS_PER_CHUNK,
    MAX_CONTEXT_TOKENS,
    N_BUCKETS,
    PREFILL_TOKENS_PER_SECOND,
    TTFT_INTERCEPT_SECONDS,
)
from src.experiments.chunks import chunk_bytes
from src.experiments.replay import ReplayExperiment


# 汇总时取均值的数值指标键
_AGGREGATED_FIELDS = (
    'processed_requests',
    'skipped_over_context_requests',
    'reads_total',
    'full_prefix_hits',
    'prefix_hit_rate',
    'availability_dependency_total',
    'availability_dependency_ok',
    'availability',
    'new_chunks_stored',
    'replica_writes',
    'repaired_chunks',
    'repair_replica_writes',
    'boundary_unwritten_deps',
    'loaded_tokens',
    'computed_prompt_tokens',
    'ttft_mean_seconds',
    # 冷/热请求分项与修复块（repaired_chunks 已在上方）
    'cold_requests',
    'hot_requests',
    'hot_reads',
    'hot_prefix_hits',
    'hot_prefix_hit_rate',
    'cold_ttft_mean_seconds',
    'hot_ttft_mean_seconds',
)


def aggregate_results(results: list[dict]) -> dict:
    """把多个种子/多次运行的结果汇总为一个摘要字典。

    数值字段输出 *_mean / *_min / *_max；stop_reason 输出列表，
    便于判断是否所有 run 都是同一停止原因。
    """
    if not results:
        raise ValueError('results 不能为空')
    summary: dict = {'runs': len(results)}
    for field in _AGGREGATED_FIELDS:
        # 指标缺失时跳过该字段：聚合层不依赖每个结果都包含全部键，
        # 便于在单测与小样本结果上复用同一实现。
        if any(field not in result for result in results):
            continue
        values = [float(result[field]) for result in results]
        summary[f'{field}_mean'] = fmean(values)
        summary[f'{field}_min'] = min(values)
        summary[f'{field}_max'] = max(values)
    # stop_reasons 仅在所有结果都提供该字段时输出；聚合层允许
    # 轻量测试结果（只有数值指标）复用同一实现。
    if all('stop_reason' in result for result in results):
        summary['stop_reasons'] = [result['stop_reason'] for result in results]
    return summary


def storage_saving(result: dict, baseline: dict) -> float:
    """计算相对 baseline 的写入字节节省比例。

    定义为 1 - result_replica_bytes / baseline_replica_bytes。
    replica_bytes 使用 replica_writes × chunk_byte_size；两个结果应来自
    同一份 trace 与相同 chunk 大小，否则直接比较没有意义。
    """
    def replica_bytes(item: dict) -> float:
        return float(item['replica_writes']) * float(item['chunk_byte_size'])

    baseline_bytes = replica_bytes(baseline)
    if baseline_bytes <= 0:
        raise ValueError('baseline 的副本写入字节必须为正数')
    return 1.0 - replica_bytes(result) / baseline_bytes


def run_experiment(
    records: list[dict],
    replica_policy,
    *,
    seeds: Iterable[int] = FAILURE_SEEDS,
    n_buckets: int = N_BUCKETS,
    bucket_capacity_bytes: int = BUCKET_CAPACITY_BYTES,
    chunk_tokens: int = CHUNK_TOKENS,
    failure_per_hour: int = FAIL_BUCKETS_PER_HOUR,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
    prefill_tokens_per_second: float = PREFILL_TOKENS_PER_SECOND,
    load_seconds_per_chunk: float = LOAD_SECONDS_PER_CHUNK,
    ttft_intercept_seconds: float = TTFT_INTERCEPT_SECONDS,
    placement: str = 'greedy',
    repair_on_miss: bool = True,
    collect_ttft_samples: bool = False,
    collect_turn_records: bool = False,
) -> list[dict]:
    """对同一策略跑多个故障种子，返回逐种子结果列表。"""
    results = []
    for seed in seeds:
        experiment = ReplayExperiment(
            records,
            replica_policy,
            n_buckets=n_buckets,
            bucket_capacity_bytes=bucket_capacity_bytes,
            chunk_tokens=chunk_tokens,
            chunk_byte_size=chunk_bytes(chunk_tokens),
            failure_per_hour=failure_per_hour,
            failure_seed=seed,
            max_context_tokens=max_context_tokens,
            prefill_tokens_per_second=prefill_tokens_per_second,
            load_seconds_per_chunk=load_seconds_per_chunk,
            ttft_intercept_seconds=ttft_intercept_seconds,
            placement=placement,
            repair_on_miss=repair_on_miss,
            collect_ttft_samples=collect_ttft_samples,
            collect_turn_records=collect_turn_records,
        )
        result = experiment.run()
        result['failure_seed'] = seed
        result['chunk_byte_size'] = chunk_bytes(chunk_tokens)
        results.append(result)
    return results
