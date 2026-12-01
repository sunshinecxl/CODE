"""测试实验 runner 的指标聚合与存储节省计算。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.runner import aggregate_results, storage_saving


def test_aggregate_results_averages_numeric_fields():
    results = [
        {'processed_requests': 10, 'prefix_hit_rate': 0.5, 'availability': 1.0,
         'ttft_mean_seconds': 0.1, 'replica_writes': 20},
        {'processed_requests': 20, 'prefix_hit_rate': 0.7, 'availability': 0.9,
         'ttft_mean_seconds': 0.3, 'replica_writes': 30},
    ]
    summary = aggregate_results(results)
    assert summary['runs'] == 2
    assert abs(summary['processed_requests_mean'] - 15.0) < 1e-9
    assert abs(summary['prefix_hit_rate_mean'] - 0.6) < 1e-9
    assert abs(summary['availability_mean'] - 0.95) < 1e-9
    assert abs(summary['ttft_mean_seconds_mean'] - 0.2) < 1e-9


def test_storage_saving_relative_to_fixed3():
    fixed2 = {'replica_writes': 200, 'processed_requests': 100,
              'new_chunks_stored': 100, 'chunk_byte_size': 10}
    fixed3 = {'replica_writes': 300, 'processed_requests': 100,
              'new_chunks_stored': 100, 'chunk_byte_size': 10}
    saving = storage_saving(fixed2, fixed3)
    assert abs(saving - 1 / 3) < 1e-9
    assert storage_saving(fixed3, fixed3) == 0.0


def test_aggregate_results_includes_cold_hot_fields():
    """聚合摘要应包含冷/热请求与修复块字段的 mean/min/max。"""
    results = [
        {
            'stop_reason': 'trace_exhausted',
            'cold_requests': 10, 'hot_requests': 90,
            'cold_ttft_mean_seconds': 0.1, 'hot_ttft_mean_seconds': 0.2,
            'hot_reads': 80, 'hot_prefix_hits': 70, 'hot_prefix_hit_rate': 0.875,
            'repaired_chunks': 5, 'repair_replica_writes': 11,
        },
        {
            'stop_reason': 'trace_exhausted',
            'cold_requests': 10, 'hot_requests': 92,
            'cold_ttft_mean_seconds': 0.3, 'hot_ttft_mean_seconds': 0.4,
            'hot_reads': 82, 'hot_prefix_hits': 72, 'hot_prefix_hit_rate': 0.878,
            'repaired_chunks': 7, 'repair_replica_writes': 13,
        },
    ]
    summary = aggregate_results(results)
    assert summary['cold_requests_mean'] == 10
    assert summary['hot_requests_mean'] == 91
    assert summary['cold_ttft_mean_seconds_min'] == 0.1
    assert summary['hot_ttft_mean_seconds_max'] == 0.4
    assert summary['hot_reads_mean'] == 81
    assert summary['hot_prefix_hits_max'] == 72
    assert summary['hot_prefix_hit_rate_mean'] == (0.875 + 0.878) / 2
    assert summary['repaired_chunks_mean'] == 6
    assert summary['repair_replica_writes_max'] == 13
