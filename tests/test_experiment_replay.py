"""测试单策略回放实验：命中、可用性、故障修复与停止条件。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.replay import ReplayExperiment
from src.storage.replica_policy import FixedReplicaPolicy


def _rec(tid, root, time, turn, prefix, prompt, output):
    """构造回放所需的最小轮次记录。"""
    return {
        'turn_identifier': tid,
        'session_root': root,
        'request_time': time,
        'turn_index': turn,
        'prefix_tokens': prefix,
        'prompt_tokens': prompt,
        'output_length': output,
    }


def _run(records, policy, **overrides):
    """用小规模参数运行回放，便于测试容量与故障边界。"""
    params = dict(
        n_buckets=4,
        bucket_capacity_bytes=100,
        chunk_tokens=4,
        chunk_byte_size=10,
        failure_per_hour=0,
        failure_seed=42,
        max_context_tokens=1000,
        prefill_tokens_per_second=100.0,
        load_seconds_per_chunk=0.01,
    )
    params.update(overrides)
    return ReplayExperiment(records, policy, **params).run()


def test_cold_start_then_full_prefix_hit():
    # 轮1: prefix=1, prompt=3, output=5 -> 上下文末 8，完成 chunk0、chunk1
    # 轮2: prefix=8 -> 依赖 chunk0/1 全部命中；本轮新增 chunk2
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 8, 10, 2),
    ]
    result = _run(records, FixedReplicaPolicy(1))
    assert result['stop_reason'] == 'trace_exhausted'
    assert result['trace_exhausted'] is True
    assert result['processed_requests'] == 2
    assert result['reads_total'] == 1
    assert result['full_prefix_hits'] == 1
    assert result['prefix_hit_rate'] == 1.0
    assert result['availability_dependency_total'] == 2
    assert result['availability_dependency_ok'] == 2
    assert result['availability'] == 1.0
    assert result['new_chunks_stored'] == 3
    assert result['replica_writes'] == 3
    # TTFT：轮1=3/100=0.03；轮2 命中 2 个 chunk -> (10-8)/100 + 2*0.01 = 0.04
    assert abs(result['ttft_mean_seconds'] - 0.035) < 1e-9
    assert result['loaded_tokens'] == 8
    assert result['computed_prompt_tokens'] == 3 + 2


def test_stops_when_chunk_cannot_meet_replica_count():
    # 每桶只能容纳 1 个 chunk（容量 100，chunk 60B）；fixed_2 用 4 个桶
    # 轮1 完成 2 个 chunk 后所有桶剩余 40B，轮2 的 chunk2 无法写 2 副本
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 8, 10, 2),
    ]
    result = _run(
        records, FixedReplicaPolicy(2),
        chunk_byte_size=60,
    )
    assert result['stop_reason'] == 'placement_failed'
    assert result['trace_exhausted'] is False
    assert result['processed_requests'] == 1
    # 失败轮不计成功：其读取/命中也不计入
    assert result['reads_total'] == 0
    assert result['full_prefix_hits'] == 0
    assert result['new_chunks_stored'] == 2
    assert result['replica_writes'] == 4
    assert result['cluster']['used_bytes'] == 240


def test_hourly_failure_causes_miss_and_repairs_history():
    # 每小时清空全部 4 个桶（等价于极端故障），第二轮必然未命中，
    # 且缺失的 chunk0/1 按原副本数重建
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:00:00+00:00', 2, 8, 10, 4),
    ]
    result = _run(
        records, FixedReplicaPolicy(1),
        failure_per_hour=4,
    )
    assert result['stop_reason'] == 'trace_exhausted'
    assert result['processed_requests'] == 2
    assert result['reads_total'] == 1
    assert result['full_prefix_hits'] == 0
    assert result['prefix_hit_rate'] == 0.0
    assert result['availability'] == 0.0
    assert result['repaired_chunks'] == 2
    assert result['repair_replica_writes'] == 2
    # 轮2 新增 chunk2（上下文末 12，chunk 边界 12 -> range(2,3)）
    assert result['new_chunks_stored'] == 3
    assert result['loaded_tokens'] == 0


def test_over_context_session_is_skipped_from_over_limit_turn():
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 20),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 23, 25, 5),
    ]
    result = _run(records, FixedReplicaPolicy(2), max_context_tokens=10)
    assert result['processed_requests'] == 0
    assert result['skipped_over_context_requests'] == 2
    assert result['new_chunks_stored'] == 0


def test_multi_session_states_are_independent():
    # 两个会话交错出现，各自维护上下文末尾与 chunk 归属
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 201, '2023-04-01T00:00:30+00:00', 1, 1, 2, 2),
        _rec(3, 101, '2023-04-01T00:01:00+00:00', 2, 8, 10, 2),
    ]
    result = _run(records, FixedReplicaPolicy(1))
    assert result['processed_requests'] == 3
    assert result['reads_total'] == 1
    assert result['full_prefix_hits'] == 1
    # 会话101：chunk0/1/2；会话201：上下文末 4 -> chunk0
    assert result['new_chunks_stored'] == 4


def test_ttft_includes_per_request_intercept():
    """TTFT 解析模型含 intercept：ttft = b0 + new_tokens/rate + chunks×per_chunk。

    intercept 是实测拟合的每请求固定开销（调度/RPC/LMCache lookup 地板延迟）。
    """
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 8, 10, 2),
    ]
    result = _run(records, FixedReplicaPolicy(1), ttft_intercept_seconds=0.5)
    # 轮1: 0.5 + 3/100 = 0.53；轮2: 0.5 + 2/100 + 2*0.01 = 0.54；均值 0.535
    assert abs(result['ttft_mean_seconds'] - 0.535) < 1e-9


def test_apply_ttft_calibration_includes_intercept():
    """主表 TTFT 重算须与回放口径一致（含 intercept）。"""
    from src.experiments.report import apply_ttft_calibration
    summaries = {
        'fixed_2': {
            'ttft_mean_seconds_mean': 0.5,
            'computed_prompt_tokens_mean': 100000.0,
            'loaded_tokens_mean': 5120.0,
            'processed_requests_mean': 200.0,
        },
    }
    fitted = {
        'prefill_tokens_per_second': 20000.0,
        'load_seconds_per_chunk': 0.01,
        'intercept_seconds': 0.2,
    }
    calibrated = apply_ttft_calibration(summaries, fitted)
    # 0.2 + 100000/20000 + (5120/256)*0.01 = 0.2 + 5 + 0.2 = 5.4
    assert abs(calibrated['fixed_2']['ttft_mean_seconds_mean'] - 5.4) < 1e-9


def test_cold_hot_request_breakdown():
    """冷/热请求分项：首轮为冷请求，后续轮为热请求。

    轮1（冷）: prefix=1, prompt=3, output=5 -> 完成 chunk0/1，无读取，
               TTFT = 3/100 = 0.03
    轮2（热）: prefix=8 -> 依赖 chunk0/1 全命中，TTFT = 2/100 + 2*0.01 = 0.04
    """
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T00:01:00+00:00', 2, 8, 10, 2),
    ]
    result = _run(records, FixedReplicaPolicy(1))
    assert result['cold_requests'] == 1
    assert result['hot_requests'] == 1
    assert result['hot_reads'] == 1
    assert result['hot_prefix_hits'] == 1
    assert result['hot_prefix_hit_rate'] == 1.0
    assert abs(result['cold_ttft_mean_seconds'] - 0.03) < 1e-9
    assert abs(result['hot_ttft_mean_seconds'] - 0.04) < 1e-9


def test_cold_hot_breakdown_with_miss_and_repair():
    """热请求未命中时：hot_prefix_hits 不计，修复块数增加。

    轮1（冷）: 完成 chunk0/1（1 副本，进桶0）
    轮2（热）: 轮1 的 chunk 已被故障清空 -> miss，修复 2 块
    """
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:01:00+00:00', 2, 8, 10, 2),
    ]
    # 每小时故障 1 桶；seed 需稳定命中桶0，这里直接校验计数关系而非具体桶号
    result = _run(
        records, FixedReplicaPolicy(1),
        failure_per_hour=1, n_buckets=1, bucket_capacity_bytes=1000,
    )
    assert result['cold_requests'] == 1
    assert result['hot_requests'] == 1
    assert result['hot_reads'] == 1
    assert result['hot_prefix_hits'] == 0
    assert result['hot_prefix_hit_rate'] == 0.0
    assert result['repaired_chunks'] == 2
    assert result['repair_replica_writes'] == 2


def test_skipped_over_context_requests_not_counted_in_cold_hot():
    """超上下文被跳过的轮次不计入冷/热请求。"""
    records = [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 600, 500),
        _rec(2, 202, '2023-04-01T00:01:00+00:00', 1, 1, 3, 5),
    ]
    result = _run(records, FixedReplicaPolicy(1), max_context_tokens=1000)
    assert result['skipped_over_context_requests'] == 1
    assert result['cold_requests'] == 1
    assert result['hot_requests'] == 0
    assert result['cold_requests'] + result['hot_requests'] == result['processed_requests']
