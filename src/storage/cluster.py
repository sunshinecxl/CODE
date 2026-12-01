"""200 个 L2 桶的容量记账、贪心副本放置与故障清理。

该模块只维护“桶 -> chunk 副本”的元数据，不直接读写 KV 字节：
- 真实 KV 数据由 LMCache FS L2 Adapter 写入对应桶目录；
- 本模块负责容量、副本数、贪心 top-k 选桶和每逻辑小时清空 2 桶的故障模拟。
这样做可以让放置策略与存储后端解耦，便于单测与后续扩展。

性能设计（全量 trace 约百万级 chunk、8760 个逻辑小时）：
1. `_bucket_chunks`：桶 -> 该桶内 chunk 集合。clear_bucket 只遍历被故障
   桶自身的数据，而不是全量 chunk 元数据；
2. `_order`：按 (-剩余容量, 桶号) 排序的有序表。贪心 top-k 只需从头扫描，
   不需要每次对 200 个桶重建候选列表；
3. `_replica_targets`：即使某 chunk 的副本全部因故障丢失，也保留其原属
   轮次的既定副本数，供“按原副本数重建”使用。
"""
from __future__ import annotations

from bisect import insort
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class PlacementDecision:
    """一次 chunk 副本放置的决策结果。"""

    success: bool
    """是否成功写入全部既定副本；失败时保证没有部分写入。"""

    buckets: list[int]
    """实际写入的桶索引；失败时为空。"""

    reason: str = ""
    """失败原因；成功时为空。"""


class BucketCluster:
    """维护全部 L2 桶的容量与副本元数据。"""

    def __init__(
        self,
        n_buckets: int,
        capacity_bytes: int,
        placement: str = 'greedy',
        placement_seed=None,
    ):
        """
        Args:
            n_buckets: 桶数量（正式实验为 200）。
            capacity_bytes: 单桶最大容量字节数（正式实验为 20 * 10^9）。
            placement: 放置模式。'greedy' 为默认的剩余容量 top-k 贪心；
                'random' 为消融实验用的均匀随机（在可容纳桶中无重复抽样），
                用于分离放置相关性对可用性的影响。
            placement_seed: random 模式的随机种子（同一 seed 放置序列
                完全可复现）；greedy 模式忽略。
        """
        if n_buckets <= 0 or capacity_bytes <= 0:
            raise ValueError('n_buckets 和 capacity_bytes 必须为正数')
        if placement not in ('greedy', 'random'):
            raise ValueError(f'未知放置模式: {placement!r}')
        self.placement = placement
        self._placement_rng = (
            random.Random(f'kv-replica-placement:{placement_seed}')
            if placement == 'random' else None
        )
        self.n_buckets = n_buckets
        self.capacity_bytes = capacity_bytes
        self._used = [0] * n_buckets
        self._remaining = [capacity_bytes] * n_buckets
        # 桶 -> 该桶内 chunk_id 集合（故障清理的倒排索引）
        self._bucket_chunks: list[set[str]] = [set() for _ in range(n_buckets)]
        # chunk_id -> {bucket_index: byte_size}
        self._locations: dict[str, dict[int, int]] = {}
        # chunk_id -> 原属轮次的既定副本数
        self._replica_targets: dict[str, int] = {}
        # (-剩余容量, 桶号) 有序表：剩余容量降序、同容量桶号升序
        self._order: list[tuple[int, int]] = [
            (-capacity_bytes, bucket) for bucket in range(n_buckets)
        ]

    # ------------------------------------------------------------------
    # 内部维护：容量有序表
    # ------------------------------------------------------------------
    def _touch(self, bucket: int) -> None:
        """某个桶的已用容量变化后，同步更新容量有序表。"""
        new_remaining = self.capacity_bytes - self._used[bucket]
        old_remaining = self._remaining[bucket]
        if new_remaining == old_remaining:
            return
        self._order.remove((-old_remaining, bucket))
        insort(self._order, (-new_remaining, bucket))
        self._remaining[bucket] = new_remaining

    def _take_top_buckets(
        self,
        byte_size: int,
        count: int,
        excluded: set[int] | None = None,
    ) -> list[int] | None:
        """从容量有序表头部贪心取出 count 个可容纳 byte_size 的桶。

        Returns:
            桶号升序列表；可用桶不足时返回 None（保证无部分写入）。
        """
        excluded = excluded or set()
        if self.placement == 'random':
            return self._take_random_buckets(byte_size, count, excluded)
        selected: list[int] = []
        for neg_remaining, bucket in self._order:
            if -neg_remaining < byte_size:
                break  # 有序表剩余容量降序，后面只会更小
            if bucket in excluded:
                continue
            selected.append(bucket)
            if len(selected) == count:
                return sorted(selected)
        return None

    def _take_random_buckets(
        self,
        byte_size: int,
        count: int,
        excluded: set[int],
    ) -> list[int] | None:
        """均匀随机选取 count 个可容纳桶（消融模式），无重复、确定性。

        Returns:
            桶号升序列表；可容纳桶不足时返回 None（保证无部分写入）。
        """
        candidates = [
            bucket for bucket in range(self.n_buckets)
            if self._remaining[bucket] >= byte_size and bucket not in excluded
        ]
        if len(candidates) < count:
            return None
        return sorted(self._placement_rng.sample(candidates, count))

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def used(self, bucket: int) -> int:
        """返回某个桶当前已使用的字节数。"""
        self._check_bucket(bucket)
        return self._used[bucket]

    def remaining(self, bucket: int) -> int:
        """返回某个桶剩余可写字节数。"""
        self._check_bucket(bucket)
        return self._remaining[bucket]

    def allocate(self, bucket: int, byte_size: int) -> None:
        """给某个桶记账指定字节数（不关联 chunk，供测试/预占用）。"""
        if byte_size < 0:
            raise ValueError('byte_size 不能为负')
        if self._remaining[bucket] < byte_size:
            raise ValueError(
                f'桶 {bucket} 容量不足: 剩余 {self._remaining[bucket]}, 需求 {byte_size}')
        self._used[bucket] += byte_size
        self._touch(bucket)

    def place_chunk(self, chunk_id: str, byte_size: int, replicas: int) -> PlacementDecision:
        """用贪心策略把一个 chunk 写入 replicas 个不同桶。

        每次选择剩余容量最多的 top-k 个桶。若可用桶不足，
        返回失败且不产生任何部分写入，保证停止条件语义清晰。
        """
        if chunk_id in self._locations:
            raise ValueError(f'chunk 已存在: {chunk_id}')
        if byte_size <= 0:
            return PlacementDecision(False, [], reason='byte_size 必须为正数')
        if replicas <= 0:
            return PlacementDecision(False, [], reason='replicas 必须为正数')

        selected = self._take_top_buckets(byte_size, replicas)
        if selected is None:
            return PlacementDecision(
                False,
                [],
                reason=f'可用桶少于副本数 {replicas}',
            )

        for bucket in selected:
            self._used[bucket] += byte_size
            self._touch(bucket)
            self._bucket_chunks[bucket].add(chunk_id)
        self._locations[chunk_id] = {bucket: byte_size for bucket in selected}
        self._replica_targets[chunk_id] = replicas
        return PlacementDecision(True, selected)

    def chunk_exists(self, chunk_id: str) -> bool:
        """该 chunk 是否仍至少存在一个副本。"""
        return bool(self._locations.get(chunk_id))

    def chunk_replicas(self, chunk_id: str) -> int:
        """返回该 chunk 的既定副本数（即使副本已全部丢失也保留目标）。"""
        return self._replica_targets.get(chunk_id, 0)

    def topup_chunk(
        self,
        chunk_id: str,
        byte_size: int,
        target_replicas: int,
    ) -> PlacementDecision:
        """把已有 chunk 补齐到 target_replicas 个副本（历史 chunk 重建用）。

        - 已达到目标：成功且不产生任何写入；
        - 可用新桶不足：失败且不产生部分写入（原子性）；
        - 已有桶不重复选入，仍按剩余容量最多者优先。
        """
        locations = self._locations.get(chunk_id, {})
        if len(locations) >= target_replicas:
            return PlacementDecision(True, [])
        if byte_size <= 0 or target_replicas <= 0:
            return PlacementDecision(False, [], reason='byte_size/target 必须为正数')
        need = target_replicas - len(locations)
        selected = self._take_top_buckets(byte_size, need, excluded=set(locations))
        if selected is None:
            return PlacementDecision(
                False,
                [],
                reason=f'可补副本桶少于需求 {need}',
            )
        for bucket in selected:
            self._used[bucket] += byte_size
            self._touch(bucket)
            self._bucket_chunks[bucket].add(chunk_id)
            locations[bucket] = byte_size
        self._locations[chunk_id] = locations
        self._replica_targets[chunk_id] = target_replicas
        return PlacementDecision(True, selected)

    def chunk_locations(self, chunk_id: str) -> list[int]:
        """返回某个 chunk 当前仍存在的副本所在桶（升序）。"""
        return sorted(self._locations.get(chunk_id, {}))

    def clear_bucket(self, bucket: int) -> list[str]:
        """模拟一个桶故障：清空其中全部 KV 副本，桶随后可复用。

        只遍历该桶自身的 chunk 倒排索引，因此单次故障成本与桶内数据量
        成正比，而不是与全系统 chunk 数成正比。

        Returns:
            被删除副本的 chunk_id 列表（按字典序，便于审计与复现）。
        """
        self._check_bucket(bucket)
        removed = []
        chunk_ids = self._bucket_chunks[bucket]
        for chunk_id in chunk_ids:
            locations = self._locations[chunk_id]
            del locations[bucket]
            if not locations:
                # 全部副本丢失：从位置表删除，但保留既定副本数供重建
                del self._locations[chunk_id]
            removed.append(chunk_id)
        chunk_ids.clear()
        self._used[bucket] = 0
        self._touch(bucket)
        return sorted(removed)

    def snapshot(self) -> dict:
        """返回容量使用快照，用于判断系统是否已存满。"""
        used_bytes = sum(self._used)
        total_bytes = self.n_buckets * self.capacity_bytes
        return {
            'n_buckets': self.n_buckets,
            'capacity_bytes_per_bucket': self.capacity_bytes,
            'total_bytes': total_bytes,
            'used_bytes': used_bytes,
            'remaining_bytes': total_bytes - used_bytes,
            'full': total_bytes - used_bytes <= 0,
            'bucket_used_bytes': list(self._used),
        }

    def _check_bucket(self, bucket: int) -> None:
        if not 0 <= bucket < self.n_buckets:
            raise ValueError(f'非法桶索引: {bucket}')
