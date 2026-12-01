"""每小时随机清空 2 个桶的确定性故障调度。

故障模型：1% 故障率 = 每逻辑小时从 200 个桶中无重复随机选择 2 个清空。
- 同一 (seed, hour) 的结果必须完全可复现（种子进随机源）；
- 同一小时内的 2 个桶互不相同；
- 桶被清空后可以复用（模拟真实故障后恢复的存储桶）。
"""
from __future__ import annotations

import random


class FailureSchedule:
    """按逻辑小时生成故障桶列表。"""

    def __init__(self, n_buckets: int, per_hour: int, seed: int):
        """Args: n_buckets 桶数；per_hour 每小时故障桶数；seed 随机种子。"""
        if n_buckets <= 0 or per_hour <= 0 or per_hour > n_buckets:
            raise ValueError('非法故障调度参数')
        self.n_buckets = int(n_buckets)
        self.per_hour = int(per_hour)
        self.seed = int(seed)

    def buckets_for_hour(self, hour: int) -> list[int]:
        """返回某个逻辑小时要清空的桶索引（升序，长度恰好 per_hour）。

        用字符串种子派生独立随机流，保证不同小时、不同种子互不影响，
        且同一参数在任何进程/任何运行轮次中都得到相同结果。
        """
        if hour < 0:
            raise ValueError('hour 必须为非负整数')
        rng = random.Random(f'kv-replica-failure:{self.seed}:{hour}')
        return sorted(rng.sample(range(self.n_buckets), self.per_hour))
