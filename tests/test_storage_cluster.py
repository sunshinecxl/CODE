"""测试 200 桶 L2 存储编排的纯逻辑：容量、贪心副本放置与故障清理。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.storage.cluster import BucketCluster, PlacementDecision


def _cluster():
    # 用小容量构造同样逻辑，便于测试容量边界
    return BucketCluster(n_buckets=5, capacity_bytes=100)


def test_greedy_topk_selects_most_free_buckets():
    cluster = _cluster()
    # 先占用部分容量：bucket1 20B、bucket2 10B
    cluster.allocate(1, 20)
    cluster.allocate(2, 10)
    decision = cluster.place_chunk(chunk_id='c1', byte_size=10, replicas=3)
    assert isinstance(decision, PlacementDecision)
    assert decision.success
    # 剩余容量 bucket0/3/4=100，bucket2=90，bucket1=80 -> top3 = 0,3,4
    assert decision.buckets == [0, 3, 4]
    assert cluster.used(0) == 10
    assert cluster.used(1) == 20
    assert cluster.used(2) == 10


def test_place_chunk_fails_without_partial_writes_when_not_enough_space():
    cluster = _cluster()
    # 所有桶剩余容量都不足以容纳 50B 的单个 chunk
    used = {0: 60, 1: 51, 2: 99, 3: 60, 4: 51}
    for bucket, size in used.items():
        cluster.allocate(bucket, size)
    decision = cluster.place_chunk(chunk_id='c2', byte_size=50, replicas=3)
    assert not decision.success
    assert decision.buckets == []
    assert decision.reason
    # 失败时不得产生任何部分写入
    assert all(cluster.used(bucket) == used[bucket] for bucket in range(5))
    assert cluster.chunk_locations('c2') == []


def test_place_chunk_fails_when_available_bucket_count_is_insufficient():
    cluster = _cluster()
    # 只有 2 个桶能容纳 80B，却要求 3 副本
    cluster.allocate(0, 50)
    cluster.allocate(1, 50)
    cluster.allocate(2, 50)
    decision = cluster.place_chunk(chunk_id='c3', byte_size=80, replicas=3)
    assert not decision.success
    assert decision.buckets == []
    assert cluster.used(3) == 0 and cluster.used(4) == 0
    assert cluster.chunk_locations('c3') == []


def test_fail_bucket_clears_replicas_and_bucket_is_reusable():
    cluster = _cluster()
    decision = cluster.place_chunk(chunk_id='c3', byte_size=10, replicas=2)
    assert decision.success
    first, second = decision.buckets
    cleared = cluster.clear_bucket(first)
    assert cleared == ['c3']
    assert cluster.used(first) == 0
    assert cluster.chunk_locations('c3') == [second]
    # 清空后的桶可以重新写入
    again = cluster.place_chunk(chunk_id='c4', byte_size=10, replicas=1)
    assert again.success
    assert first in again.buckets


def test_turn_replica_count_is_applied_to_every_chunk():
    cluster = _cluster()
    placements = []
    for chunk_id in ('t1-c0', 't1-c1'):
        placements.append(cluster.place_chunk(chunk_id, byte_size=5, replicas=2))
    assert all(p.success and len(p.buckets) == 2 for p in placements)
    # 一轮的两个 chunk 可以分布在不同桶中，但每个 chunk 恰好 2 个副本
    assert len(set().union(*(set(p.buckets) for p in placements))) >= 2


def test_full_system_reports_all_buckets_full():
    cluster = BucketCluster(n_buckets=3, capacity_bytes=10)
    for i in range(3):
        decision = cluster.place_chunk(f'x{i}', 10, replicas=1)
        assert decision.success
    state = cluster.snapshot()
    assert state['full']
    assert state['remaining_bytes'] == 0


def test_chunk_exists_and_replica_accessors():
    cluster = _cluster()
    assert not cluster.chunk_exists('c9')
    cluster.place_chunk('c9', 10, 2)
    assert cluster.chunk_exists('c9')
    assert cluster.chunk_replicas('c9') == 2
    first, second = cluster.chunk_locations('c9')
    cluster.clear_bucket(first)
    assert cluster.chunk_exists('c9')
    assert cluster.chunk_replicas('c9') == 2  # 原副本数保留，供重建使用
    cluster.clear_bucket(second)
    assert not cluster.chunk_exists('c9')


def test_topup_chunk_restores_to_target_replicas():
    cluster = BucketCluster(n_buckets=5, capacity_bytes=100)
    cluster.place_chunk('c1', 10, 1)
    assert len(cluster.chunk_locations('c1')) == 1
    decision = cluster.topup_chunk('c1', 10, 3)
    assert decision.success
    assert len(cluster.chunk_locations('c1')) == 3


def test_topup_chunk_fails_atomically_when_space_insufficient():
    cluster = BucketCluster(n_buckets=2, capacity_bytes=15)
    cluster.place_chunk('c1', 10, 1)  # 只写桶 0；桶 1 先被其他数据占用
    cluster.allocate(1, 10)           # 两桶剩余容量都只有 5B
    decision = cluster.topup_chunk('c1', 10, 2)
    assert not decision.success
    assert decision.buckets == []
    assert decision.reason
    # 不产生部分写入
    assert len(cluster.chunk_locations('c1')) == 1
    assert cluster.used(0) == 10 and cluster.used(1) == 10


def test_topup_chunk_is_noop_when_already_at_target():
    cluster = BucketCluster(n_buckets=3, capacity_bytes=100)
    cluster.place_chunk('c1', 10, 2)
    decision = cluster.topup_chunk('c1', 10, 2)
    assert decision.success
    assert decision.buckets == []
    assert len(cluster.chunk_locations('c1')) == 2
