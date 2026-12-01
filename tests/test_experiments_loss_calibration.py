"""测试 validation 基线回放的副本级丢失率校准。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments.loss_calibration import calibrate_loss_rates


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


def _records():
    """两个会话、跨 3 个逻辑小时的多轮 trace（无超上下文）。"""
    return [
        _rec(1, 101, '2023-04-01T00:00:00+00:00', 1, 1, 3, 5),
        _rec(2, 101, '2023-04-01T01:00:00+00:00', 2, 8, 10, 2),
        _rec(3, 101, '2023-04-01T02:00:00+00:00', 3, 12, 14, 2),
        _rec(4, 202, '2023-04-01T00:30:00+00:00', 1, 1, 3, 5),
        _rec(5, 202, '2023-04-01T01:30:00+00:00', 2, 8, 10, 2),
    ]


def _calibrate(records, seeds=(42,), **overrides):
    params = dict(
        n_buckets=4,
        bucket_capacity_bytes=1000,
        chunk_tokens=4,
        chunk_byte_size=10,
        failure_per_hour=1,
        max_context_tokens=1000,
    )
    params.update(overrides)
    return calibrate_loss_rates(records, seeds, **params)


def test_no_failure_yields_zero_loss_rates():
    """无故障时任何副本级的可用性都是 1，丢失率为 0。"""
    result = _calibrate(_records(), failure_per_hour=0)
    assert result['loss_by_replicas'] == {1: 0.0, 2: 0.0, 3: 0.0}


def test_fewer_replicas_lose_more():
    """故障下副本越少丢失越多：L1 >= L2 >= L3 >= 0。"""
    result = _calibrate(_records(), seeds=(42, 1042), n_buckets=2)
    rates = result['loss_by_replicas']
    assert rates[1] >= rates[2] >= rates[3] >= 0.0
    assert rates[1] > 0.0  # 1 副本在每小时清 1/2 桶下必然有丢失
    # 明细包含每个副本级逐种子的可用性
    assert len(result['availability_by_replicas'][1]) == 2


def test_deterministic_for_same_seed():
    """相同种子下校准结果确定一致。"""
    first = _calibrate(_records(), seeds=(42,))
    second = _calibrate(_records(), seeds=(42,))
    assert first == second
